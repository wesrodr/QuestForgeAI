"""Preparação, avaliação e ajuste experimental condicionado QuestForge 15.3.

Offline, sem serviços externos. Nunca lê o split de teste e nunca escreve em
checkpoints oficiais ou nos artefatos das etapas anteriores.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import replace
import csv
import hashlib
import json
import random
import statistics
import time
from collections import Counter
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.training.byte_bpe import ByteBPETokenizer
from backend.training.checkpoint import capture_rng_state, load_checkpoint, save_checkpoint
from backend.training.conditioned import encode_conditioned_example, collate_conditioned
from backend.generation.generator import generate_text

RUN = ROOT / "artifacts" / "etapa_15_3_2026-11-29"
TOKENIZER_PATH = ROOT / "artifacts/etapa_11_4_2026-11-26/tokenizer_bpe_4096.json"
PRETRAIN = ROOT / "checkpoints/etapa_11_4_2026-11-26/pretraining/questforge_pretraining_best_010000.pt"
SPECIALIZED = ROOT / "checkpoints/etapa_11_4_2026-11-26/specialization_from_best_v3/questforge_specialization_from_best_v3_best_002000.pt"
PILOT = ROOT / "artifacts/etapa_15_2_2026-11-29/checkpoints/minigpt_instruction_pilot_context_fields_0600.pt"
MANIFEST = ROOT / "dataset/splits_manifest.json"
QUESTS = ROOT / "dataset/quests.txt"
BLOCK = 256
VARIANTS = (("gere", "Gere uma missão."), ("crie", "Crie uma missão."))


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def source_records():
    """Only accesses rows marked train/validation; test body is not read."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    eligible = [m for m in manifest["records"] if m["split"] in ("train", "validation")]
    # Parse source sections once, but do not tokenize, derive, or retain test rows.
    sections = QUESTS.read_text(encoding="utf-8").split("\n\n")
    if len(sections) != len(manifest["records"]):
        raise ValueError("quests.txt e manifesto divergem em quantidade.")
    result = {"train": [], "validation": []}
    for meta in eligible:
        raw = sections[meta["index"]].strip()
        if not raw:
            raise ValueError(f"Registro vazio em {meta['id']}.")
        head, sep, tail = raw.partition("[TITULO]")
        if not sep:
            raise ValueError(f"Registro sem [TITULO]: {meta['id']}")
        fields = {}
        for tag in ("[TEMA]", "[DIFICULDADE]", "[TIPO]"):
            _, found, rest = head.partition(tag)
            if not found:
                raise ValueError(f"Registro {meta['id']} sem {tag}")
            fields[tag] = rest.splitlines()[0].strip()
        # Use factual metadata only. Description/universe/constraints are not
        # present in source, and must not be inferred from target prose.
        for variant, instruction in VARIANTS:
            prompt = (f"[INSTRUCAO] {instruction}\n[TEMA] {fields['[TEMA]']}\n"
                      f"[DIFICULDADE] {fields['[DIFICULDADE]']}\n[TIPO] {fields['[TIPO]']}\n"
                      "[UNIVERSO] \n[DESCRICAO] \n[RESTRICOES] \n[TITULO]")
            result[meta["split"]].append({
                "id": f"{meta['id']}_{variant}", "source_id": meta["id"],
                "family": meta.get("family"), "split": meta["split"],
                "theme": fields["[TEMA]"], "difficulty": fields["[DIFICULDADE]"],
                "type": fields["[TIPO]"], "prompt_variant": variant,
                # Prompt already ends with [TITULO]; target begins with its value.
                "prompt": prompt, "target": tail,
                "origin": "dataset/quests.txt; original family split",
            })
    return result


def tokenizer():
    return ByteBPETokenizer.from_state(json.loads(TOKENIZER_PATH.read_text(encoding="utf-8")))


def encoded_rows(rows, tok, block=BLOCK):
    encoded, excluded = [], []
    for row in rows:
        try:
            item = encode_conditioned_example(row["id"], row["prompt_variant"],
                                               row["prompt"], row["target"], tok.encode, block)
            encoded.append(item)
        except ValueError as exc:
            excluded.append({"id": row["id"], "reason": str(exc)})
    return encoded, excluded


def evaluate(model, examples, device, batch_size=4):
    model.eval()
    loss_sum = tokens = 0
    with torch.inference_mode():
        for start in range(0, len(examples), batch_size):
            ix = range(start, min(start + batch_size, len(examples)))
            x, y = collate_conditioned(examples, ix, device)
            logits, _ = model(x)
            loss_sum += float(F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100,
                                              reduction="sum"))
            tokens += int((y != -100).sum())
    return {"loss": loss_sum / tokens, "tokens": tokens, "examples": len(examples)}


def dataset_audit(rows, tok):
    stats, serialized = {}, {}
    for split, records in rows.items():
        lengths, answer_lengths, prompt_lengths = [], [], []
        exact = set(); answer_set = set(); family_set = set(); incomplete = 0
        theme, types, difficulties = Counter(), Counter(), Counter()
        for row in records:
            p, a = len(tok.encode(row["prompt"])), len(tok.encode(row["target"]))
            prompt_lengths.append(p); answer_lengths.append(a); lengths.append(p + a - 1)
            exact.add(row["prompt"] + row["target"]); answer_set.add(row["target"])
            if row["family"] is not None: family_set.add(row["family"])
            theme[row["theme"]] += 1; types[row["type"]] += 1; difficulties[row["difficulty"]] += 1
            required = ("[TITULO]", "[CONTEXTO]", "[OBJETIVO]", "[OBSTACULO]", "[RECOMPENSA]", "[FIM]")
            full = row["prompt"] + row["target"]
            incomplete += any(full.count(tag) != 1 for tag in required)
        ordered = sorted(lengths)
        stats[split] = {"pairs": len(records), "unique_requests": len({r["source_id"] for r in records}),
                        "unique_targets": len(answer_set), "families": len(family_set),
                        "duplicate_serializations": len(records) - len(exact),
                        "min_tokens": min(lengths), "mean_tokens": statistics.mean(lengths),
                        "median_tokens": statistics.median(lengths),
                        "p95_tokens": ordered[int(.95 * (len(ordered)-1))], "max_tokens": max(lengths),
                        "prompt_min": min(prompt_lengths), "prompt_max": max(prompt_lengths),
                        "answer_min": min(answer_lengths), "answer_max": max(answer_lengths),
                        "over_window": sum(n > BLOCK for n in lengths), "marker_or_structure_failures": incomplete,
                        "themes": dict(theme), "types": dict(types), "difficulties": dict(difficulties),
                        "description_examples": 0, "detailed_description_examples": 0,
                        "empty_description_examples": len(records)}
        serialized[split] = records
    return stats, serialized


def prepare():
    tok = tokenizer(); rows = source_records(); stats, _ = dataset_audit(rows, tok)
    data_dir = RUN / "derived_data"
    for split, records in rows.items():
        path = data_dir / f"{split}_instruction_pairs.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    train, train_excluded = encoded_rows(rows["train"], tok)
    valid, valid_excluded = encoded_rows(rows["validation"], tok)
    audit = {"source": "dataset/quests.txt + dataset/splits_manifest.json", "tokenizer": tok.to_state()["version"],
             "block_size": BLOCK, "source_split_audit": stats, "encoded": {"train_fit": len(train),
             "validation_fit": len(valid), "train_excluded": train_excluded, "validation_excluded": valid_excluded},
             "method": "two instruction phrasings per source mission; same target, not new story; only source theme/type/difficulty; optional context stays empty to avoid leakage; test split not used",
             "external_data_or_models": False}
    write_json(RUN / "dataset_audit.json", audit)
    return tok, rows, train, valid, audit


def compare_starts(train, valid):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    candidates = {"bpe_pretraining_10000": PRETRAIN, "mission_specialization_2000": SPECIALIZED,
                  "stage_15_2_pilot_selected_525": PILOT}
    out = {}
    for name, path in candidates.items():
        state = load_checkpoint(path, map_location=dev, restore_optimizer=False)
        if state.model.block_size != BLOCK:
            out[name] = {"error": f"janela incompatível {state.model.block_size}"}; continue
        out[name] = {"checkpoint": str(path.relative_to(ROOT)), "iteration": state.iteration,
                     "params": sum(p.numel() for p in state.model.parameters()),
                     "train_loss_on_conditioned_train": evaluate(state.model, train, dev)["loss"],
                     "loss_on_same_validation": evaluate(state.model, valid, dev)["loss"],
                     "device": str(dev)}
    write_json(RUN / "checkpoint_start_comparison.json", out)
    return out


def overfit_probe(source, tok, examples, device, seed=153001, steps=60):
    """Diagnostic on cloned in-memory weights; no probe checkpoint is saved."""
    from backend.training.checkpoint import load_checkpoint
    src = load_checkpoint(source, map_location=device, restore_optimizer=False)
    model = src.model
    subset = examples[:min(8, len(examples))]
    initial = evaluate(model, subset, device)["loss"]
    gen = torch.Generator().manual_seed(seed); random.seed(seed); torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
    nonzero = False; start = time.perf_counter(); model.train()
    for _ in range(steps):
        ix = torch.randint(len(subset), (4,), generator=gen).tolist()
        x, y = collate_conditioned(subset, ix, device)
        optimizer.zero_grad(set_to_none=True); _, loss = model(x, y); loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        nonzero |= bool(torch.isfinite(norm) and norm.item() > 0)
        optimizer.step()
    final = evaluate(model, subset, device)["loss"]
    return {"steps": steps, "examples": len(subset), "initial_loss": initial, "final_loss": final,
            "loss_decreased": final < initial, "nonzero_finite_gradients": nonzero,
            "elapsed_seconds": time.perf_counter()-start, "saved": False}


def train(steps=1000, seed=153015, lr=5e-6, source=PILOT):
    tok, rows, train_rows, valid_rows, audit = prepare()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = Path(source)
    tr = train_rows; va = valid_rows
    probe = overfit_probe(source, tok, tr, device)
    write_json(RUN / "overfit_probe.json", probe)
    if not probe["loss_decreased"] or not probe["nonzero_finite_gradients"]:
        raise RuntimeError(f"Probe de aprendizado falhou: {probe}")
    base = load_checkpoint(source, map_location=device, restore_optimizer=False)
    model = base.model
    cfg = replace(base.config, batch_size=4, learning_rate=lr, max_iters=steps,
                  eval_interval=100, eval_iters=1, weight_decay=0.01, grad_clip=1.0,
                  seed=seed, device=device)
    random.seed(seed); torch.manual_seed(seed)
    if device.type == "cuda": torch.cuda.manual_seed_all(seed); torch.cuda.reset_peak_memory_stats()
    data_gen = torch.Generator(device="cpu").manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    start_eval = evaluate(model, tr, device); start_val = evaluate(model, va, device)
    hist = [{"step": 0, "train_loss": start_eval["loss"], "validation_loss": start_val["loss"], "elapsed_seconds": 0.0}]
    best_loss = start_val["loss"]; best_step = 0
    best_state = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
    best_opt = copy.deepcopy(opt.state_dict()); stale=0; actual=0; processed_tokens=0; t0=time.perf_counter()
    interval=100; patience=5; batch_size=4
    for step in range(1, steps+1):
        ids = torch.randint(len(tr), (batch_size,), generator=data_gen).tolist()
        x,y = collate_conditioned(tr, ids, device)
        processed_tokens += int((y != -100).sum())
        model.train(); opt.zero_grad(set_to_none=True); _, loss = model(x,y)
        if not torch.isfinite(loss): raise RuntimeError(f"Non-finite loss at step {step}")
        loss.backward(); grad = torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        if not torch.isfinite(grad): raise RuntimeError(f"Non-finite gradient at step {step}")
        opt.step(); actual=step
        if step % interval == 0 or step == steps:
            trm=evaluate(model,tr,device); vam=evaluate(model,va,device)
            item={"step":step,"train_loss":trm["loss"],"validation_loss":vam["loss"],
                  "elapsed_seconds":time.perf_counter()-t0,
                  "cuda_peak_bytes":torch.cuda.max_memory_allocated() if device.type=="cuda" else 0}
            hist.append(item); print(json.dumps(item),flush=True)
            if vam["loss"] < best_loss-1e-4:
                best_loss=vam["loss"]; best_step=step
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                best_opt=copy.deepcopy(opt.state_dict()); stale=0
            else:
                stale+=1
            if stale>=patience:
                break
    elapsed=time.perf_counter()-t0
    model.load_state_dict({k:v.to(device) for k,v in best_state.items()}); model.eval()
    opt.load_state_dict(best_opt)
    best_path=RUN/"checkpoints"/f"conditioned_best_step_{best_step:05d}.pt"
    if best_path.exists(): raise FileExistsError(f"O checkpoint experimental já existe: {best_path}")
    save_checkpoint(best_path,model,opt,best_step,cfg,hist,tok.to_state(),
                    capture_rng_state(generators={"data":data_gen}))
    fields=list(dict.fromkeys(key for record in hist for key in record))
    with (RUN/"training_history.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(hist)
    metrics={"source_checkpoint":str(source.relative_to(ROOT)),"source_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
             "selected_checkpoint":str(best_path.relative_to(ROOT)),"selected_sha256":hashlib.sha256(best_path.read_bytes()).hexdigest(),
             "device":str(device),"params":sum(p.numel() for p in model.parameters()),"block_size":model.block_size,
             "requested_steps":steps,"actual_steps":actual,"best_step":best_step,"elapsed_seconds":elapsed,
             "processed_supervised_answer_tokens_exact":processed_tokens,
             "train_unique_answer_tokens":sum(x.target_tokens for x in tr),"train_pairs":len(tr),"validation_pairs":len(va),
             "initial_train_loss":hist[0]["train_loss"],"initial_validation_loss":hist[0]["validation_loss"],
             "best_validation_loss":best_loss,"final_attempt_train_loss":hist[-1]["train_loss"],
             "final_attempt_validation_loss":hist[-1]["validation_loss"],"peak_cuda_bytes":torch.cuda.max_memory_allocated() if device.type=="cuda" else 0,
             "estimated_seconds_per_update":elapsed/max(actual,1),"history":hist,
             "config":{"batch_size":batch_size,"learning_rate":lr,"weight_decay":0.01,"gradient_clip":1.0,
                       "evaluation_interval":interval,"early_stop_patience_evaluations":patience,"seed":seed,
                       "loss":"causal cross-entropy, answer tokens only; padding ignored_index=-100"},
             "note":"No test split used; held-out 15.3 generalization requests are kept outside training."}
    write_json(RUN/"training_metrics.json",metrics)
    return metrics


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("prepare","compare","train","generate","conditioning","regression"))
    parser.add_argument("--steps",type=int,default=1000); parser.add_argument("--seed",type=int,default=153015)
    parser.add_argument("--lr",type=float,default=5e-6); parser.add_argument("--source",type=Path,default=PILOT)
    parser.add_argument("--output-dir",type=Path,help="diretório de saída isolado para este experimento")
    args=parser.parse_args()
    if args.output_dir is not None:
        global RUN
        RUN=args.output_dir.resolve()
    tok, rows, tr, va, audit=prepare()
    print(json.dumps({"audit":audit["source_split_audit"],"train_encoded":len(tr),"validation_encoded":len(va)},ensure_ascii=False))
    if args.command=="compare": print(json.dumps(compare_starts(tr,va),ensure_ascii=False,indent=2))
    elif args.command=="train": print(json.dumps(train(args.steps,args.seed,args.lr,args.source),ensure_ascii=False,indent=2))
    elif args.command=="generate": generate_evaluation()
    elif args.command=="conditioning": conditioning_probe()
    elif args.command=="regression": exact_regression_cases()


def generate_evaluation():
    """Raw, same-prompt/seed comparison; all prompts are outside pair training."""
    from backend.generation.generator import load_generator
    from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
    from backend.hybrid.neural_model import load_planner
    from experiments.etapa_15_2_probe import requests, prompt_for

    models = {
        "specialization_preconditioned": SPECIALIZED,
        "stage_15_2_pilot": PILOT,
        "stage_15_3_candidate": RUN/"checkpoints/conditioned_best_step_01000.pt",
    }
    out=[]; device="cpu"
    for label,path in models.items():
        model,tok=load_generator(path,device)
        if model.training: raise AssertionError("modelo não entrou em eval")
        for req in requests():
            prompt=prompt_for(req); torch.manual_seed(req["seed"])
            raw=generate_text(model,tok,prompt,160,0.7,20,"[FIM]")
            completion=raw[len(prompt):] if raw.startswith(prompt) else raw
            out.append({"model":label,"checkpoint":str(path.relative_to(ROOT)),"request":req,
                        "prompt":prompt,"seed":req["seed"],"temperature":0.7,"top_k":20,
                        "max_new_tokens":160,"raw_output":raw,"completion":completion,
                        "structural_fields_once":all(raw.count(tag)==1 for tag in
                            ("[TITULO]","[CONTEXTO]","[OBJETIVO]","[OBSTACULO]","[RECOMPENSA]")),
                        "fim": "[FIM]" in completion})
    write_json(RUN/"raw_model_generations.json",out)
    hybrid=QuestForgeHybrid(load_planner(ROOT/"checkpoints/hybrid/narrative_planner_best_v2.pt"))
    hout=[]
    for req in requests():
        item=MissionRequest(req["theme"],req["type"],req["difficulty"],req["description"],req["universe"],"",req["seed"])
        result=hybrid.generate_one(item,mode="neural")
        hout.append({"model":"stage_15_1_neuro_symbolic","request":req,
                     "raw_output":result["text"],"validation":result.get("validation")})
    write_json(RUN/"stage_15_1_comparison_generations.json",hout)
    summary={}
    for label in [*models,"stage_15_1_neuro_symbolic"]:
        records=[r for r in (out if label in models else hout) if r["model"]==label]
        if label in models:
            summary[label]={"samples":len(records),"structurally_complete":sum(r["structural_fields_once"] for r in records),
                            "fim":sum(r["fim"] for r in records),"request_conditioned_cases":
                            {r["request"]["id"]:{"complete":r["structural_fields_once"],"fim":r["fim"]} for r in records}}
    summary["stage_15_1_neuro_symbolic"]={"samples":len(hout),"validated":sum(bool(x.get("validation",{}).get("valid")) for x in hout)}
    write_json(RUN/"generation_summary.json",summary)
    print(json.dumps(summary,ensure_ascii=True,indent=2))


def conditioning_probe():
    """One-field-at-a-time same-seed sensitivity probe; differences aren't quality proof."""
    from backend.generation.generator import load_generator
    from experiments.etapa_15_2_probe import prompt_for
    model,tok=load_generator(RUN/"checkpoints/conditioned_best_step_01000.pt","cpu")
    base={"id":"base","theme":"Matemática","type":"Investigação","difficulty":"Média",
          "description":"Professor de matemática","universe":"","constraints":"","seed":153155}
    variants=[("theme", "Futebol"),("type","Sabotagem"),("difficulty","Difícil"),
              ("description","Professora de matemática"),("description",""),
              ("universe","Uma cidade orbital"),("constraints","Sem violência gráfica")]
    from dataclasses import replace
    outputs=[]
    for field,value in [("base",None),*variants]:
        req=dict(base)
        if field!="base": req[field]=value
        prompt=prompt_for(req); torch.manual_seed(base["seed"])
        raw=generate_text(model,tok,prompt,96,0.7,20,"[FIM]")
        outputs.append({"field_changed":field,"value":value,"prompt":prompt,"seed":base["seed"],"raw_output":raw})
    base_text=outputs[0]["raw_output"]
    for item in outputs[1:]: item["output_differs_from_base"]=item["raw_output"]!=base_text
    result={"model":"stage_15_3_candidate","checkpoint":str((RUN/"checkpoints/conditioned_best_step_01000.pt").relative_to(ROOT)),
            "same_seed":base["seed"],"cases":outputs,
            "different_outputs":sum(bool(x.get("output_differs_from_base")) for x in outputs[1:]),
            "total_single_field_changes":len(variants),
            "interpretation":"Output difference is only a sensitivity check; it does not establish semantic adherence."}
    write_json(RUN/"conditioning_probe.json",result)
    print(json.dumps({k:v for k,v in result.items() if k!="cases"},ensure_ascii=True,indent=2))


def exact_regression_cases():
    """Specified generalization prompts, kept outside training and dev loss."""
    from backend.generation.generator import load_generator
    from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
    from backend.hybrid.neural_model import load_planner
    cases=[
        {"id":"math_exact","theme":"Matematica","type":"Investigação","difficulty":"Média",
         "description":"Professor de matematica","universe":"","constraints":"","seed":153201},
        {"id":"runner_exact","theme":"Corredor","type":"Proteção","difficulty":"Média",
         "description":"Ao correr, o corredor encontrou um corpo.","universe":"","constraints":"","seed":153202},
        {"id":"football_exact","theme":"Futebol","type":"Sabotagem","difficulty":"Difícil",
         "description":"","universe":"","constraints":"","seed":153203},
    ]
    checkpoints={"specialization_preconditioned":SPECIALIZED,"stage_15_2_pilot":PILOT,
                 "stage_15_3_candidate":RUN/"checkpoints/conditioned_best_step_01000.pt"}
    results=[]
    for label,path in checkpoints.items():
        model,tok=load_generator(path,"cpu")
        for case in cases:
            prompt=(f"[INSTRUCAO] Gere uma missão.\n[TEMA] {case['theme']}\n[DIFICULDADE] {case['difficulty']}\n"
                    f"[TIPO] {case['type']}\n[UNIVERSO] {case['universe']}\n[DESCRICAO] {case['description']}\n"
                    f"[RESTRICOES] {case['constraints']}\n[TITULO]")
            torch.manual_seed(case["seed"])
            raw=generate_text(model,tok,prompt,160,.7,20,"[FIM]")
            completion=raw[len(prompt):] if raw.startswith(prompt) else raw
            assembled=f"[TEMA] {case['theme']}\n[DIFICULDADE] {case['difficulty']}\n[TIPO] {case['type']}\n[TITULO]"+completion
            from backend.generation.validation import validate_generated_quest
            results.append({"model":label,"request":case,"prompt":prompt,"seed":case["seed"],
                            "raw_output":raw,"completion":completion,
                            "strict_validation":validate_generated_quest(assembled)})
    hybrid=QuestForgeHybrid(load_planner(ROOT/"checkpoints/hybrid/narrative_planner_best_v2.pt"))
    for case in cases:
        req=MissionRequest(case["theme"],case["type"],case["difficulty"],case["description"],
                           case["universe"],case["constraints"],case["seed"])
        result=hybrid.generate_one(req,mode="neural")
        results.append({"model":"stage_15_1_neuro_symbolic","request":case,"raw_output":result["text"],
                        "strict_validation":result["validation"],"semantic_validation":result["semantic_validation"]})
    write_json(RUN/"exact_regression_cases.json",results)
    summary={}
    for label in checkpoints:
        rr=[r for r in results if r["model"]==label]
        summary[label]={"complete":sum(r['strict_validation']['valid'] for r in rr),"of":len(rr),
                        "fim":sum('[FIM]' in r['raw_output'] for r in rr)}
    rr=[r for r in results if r['model']=='stage_15_1_neuro_symbolic']
    summary['stage_15_1_neuro_symbolic']={"complete":sum(r['strict_validation']['valid'] for r in rr),"of":len(rr),
                                           "causal_semantic_valid":sum(r['semantic_validation']['valid'] for r in rr)}
    write_json(RUN/"exact_regression_summary.json",summary)
    print(json.dumps(summary,ensure_ascii=True,indent=2))

if __name__=="__main__": main()
