"""Controlled, offline Stage 15.2 probe. Never writes to source datasets/checkpoints."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.generation.generator import generate_text, load_generator
from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
from backend.hybrid.neural_model import load_planner
from backend.training.byte_bpe import ByteBPETokenizer
from backend.training.checkpoint import capture_rng_state, load_checkpoint, save_checkpoint
from backend.training.config import TrainingConfig

RUN = ROOT / "artifacts" / "etapa_15_2_2026-11-29"
BASE = ROOT / "checkpoints" / "etapa_11_4_2026-11-26" / "specialization_from_best_v3" / "questforge_specialization_from_best_v3_best_002000.pt"
TOKENIZER = ROOT / "artifacts" / "etapa_11_4_2026-11-26" / "tokenizer_bpe_4096.json"
PLANNER = ROOT / "checkpoints" / "hybrid" / "narrative_planner_best_v2.pt"
MANIFEST = ROOT / "dataset" / "splits_manifest.json"
QUESTS = ROOT / "dataset" / "quests.txt"


def read_rows(tokenizer: ByteBPETokenizer):
    quests = [q.strip() for q in QUESTS.read_text(encoding="utf-8").split("\n\n") if q.strip()]
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if len(quests) != len(manifest["records"]):
        raise ValueError("Dataset e manifesto não correspondem.")
    rows = {"train": [], "validation": []}
    for meta in manifest["records"]:
        split = meta["split"]
        if split not in rows:
            continue
        text = quests[meta["index"]]
        head, sep, body = text.partition("[TITULO]")
        if not sep:
            raise ValueError(f"Registro sem [TITULO]: {meta.get('id')}")
        # These are the only request values in the original record. Do not infer
        # a user description from the expected answer; no held-out text is used.
        fields = {}
        for tag in ("[TEMA]", "[DIFICULDADE]", "[TIPO]"):
            before, found, rest = head.partition(tag)
            if not found:
                raise ValueError(f"Registro sem {tag}: {meta.get('id')}")
            value = rest.splitlines()[0].strip()
            fields[tag] = value
        prompt = ("[INSTRUCAO] Gere uma missão.\n"
                  f"[TEMA] {fields['[TEMA]']}\n"
                  f"[DIFICULDADE] {fields['[DIFICULDADE]']}\n"
                  f"[TIPO] {fields['[TIPO]']}\n"
                  "[UNIVERSO] \n[DESCRICAO] \n[RESTRICOES] \n[TITULO]")
        target = body
        rows[split].append({"id": meta["id"], "theme": fields["[TEMA]"],
                            "difficulty": fields["[DIFICULDADE]"], "type": fields["[TIPO]"],
                            "prompt": prompt, "target": target, "source_text": text})
    return rows


def encode_records(rows, tokenizer, block_size):
    encoded = []
    for row in rows:
        prefix = tokenizer.encode(row["prompt"])
        answer = tokenizer.encode(row["target"])
        ids = prefix + answer
        # Do not silently truncate target text; such records are excluded and
        # counted. The original 256-token window is kept unchanged.
        if len(ids) - 1 > block_size:
            continue
        encoded.append((torch.tensor(ids, dtype=torch.long), len(prefix)))
    return encoded


def batch(examples, indices, device):
    selected = [examples[i] for i in indices]
    width = max(len(ids) - 1 for ids, _ in selected)
    x = torch.zeros((len(selected), width), dtype=torch.long)
    y = torch.full((len(selected), width), -100, dtype=torch.long)
    for i, (ids, prefix_len) in enumerate(selected):
        n = len(ids) - 1
        x[i, :n] = ids[:-1]
        y[i, :n] = ids[1:]
        # The final instruction token predicts the first title token.
        y[i, :max(0, prefix_len - 1)] = -100
    return x.to(device), y.to(device)


@torch.inference_mode()
def evaluate(model, examples, device):
    model.eval()
    total_loss = total_tokens = 0
    for start in range(0, len(examples), 4):
        x, y = batch(examples, range(start, min(start + 4, len(examples))), device)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1),
                               ignore_index=-100, reduction="sum")
        total_loss += float(loss)
        total_tokens += int((y != -100).sum())
    return {"loss": total_loss / max(1, total_tokens), "tokens": total_tokens,
            "records": len(examples)}


def prompt_for(row):
    universe = row.get("universe", "")
    description = row.get("description", "")
    constraints = row.get("constraints", "")
    return ("[INSTRUCAO] Gere uma missão.\n"
            f"[TEMA] {row['theme']}\n[DIFICULDADE] {row['difficulty']}\n"
            f"[TIPO] {row['type']}\n[UNIVERSO] {universe}\n"
            f"[DESCRICAO] {description}\n[RESTRICOES] {constraints}\n[TITULO]")


def requests():
    return [
        {"id":"math_entity_only","theme":"Matemática","type":"Investigação","difficulty":"Média","description":"Professor de matemática","universe":"","seed":1090766977522750897},
        {"id":"chem_short","theme":"Química","type":"Exploração","difficulty":"Fácil","description":"Uma estudante encontra cristais que mudam de cor ao amanhecer.","universe":"","seed":2301},
        {"id":"football_no_description","theme":"Futebol","type":"Sabotagem","difficulty":"Difícil","description":"","universe":"","seed":2302},
        {"id":"running_event","theme":"Corrida","type":"Proteção","difficulty":"Média","description":"Ao correr, a atleta encontra um corpo na trilha.","universe":"","seed":2303},
        {"id":"astronomy_location","theme":"Astronomia","type":"Resgate","difficulty":"Difícil","description":"A equipe perde contato com a observadora na estação lunar.","universe":"","seed":2304},
        {"id":"cooking_object","theme":"Culinária","type":"Investigação","difficulty":"Fácil","description":"O caderno de receitas da cozinheira desapareceu antes do festival.","universe":"","seed":2305},
        {"id":"custom_universe","theme":"Civilização submarina","type":"Diplomacia","difficulty":"Média","description":"Duas comunidades disputam cristais usados para energia.","universe":"Uma civilização submarina que utiliza cristais como fonte de energia","seed":2306},
        {"id":"medicine_actor","theme":"Medicina","type":"Contenção","difficulty":"Difícil","description":"Uma médica percebe inconsistências nos registros de uma ala hospitalar.","universe":"","seed":2307},
        {"id":"music_event","theme":"Música","type":"Recuperação","difficulty":"Média","description":"Durante um concerto, a maestrina recebe uma carta anônima.","universe":"","seed":2308},
        {"id":"architecture_constraints","theme":"Arquitetura","type":"Construção","difficulty":"Fácil","description":"Uma ponte histórica precisa reabrir antes da feira.","universe":"","seed":2309},
        {"id":"law_conflicting_documents","theme":"Direito","type":"Investigação","difficulty":"Difícil","description":"Uma defensora recebe duas cópias diferentes do mesmo contrato.","universe":"","seed":2310},
        {"id":"agriculture_threat","theme":"Agricultura","type":"Sobrevivência","difficulty":"Difícil","description":"Uma praga ameaça a colheita de uma estufa comunitária.","universe":"","seed":2311},
    ]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def make_records(tokenizer):
    rows = read_rows(tokenizer)
    for split in rows:
        out = [{k: r[k] for k in ("id", "theme", "type", "difficulty", "prompt", "target")} for r in rows[split]]
        path = RUN / "derived_data" / f"{split}_instruction_pairs.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
    return rows


def baseline():
    RUN.mkdir(parents=True, exist_ok=True)
    tok_state = json.loads(TOKENIZER.read_text(encoding="utf-8"))
    tokenizer = ByteBPETokenizer.from_state(tok_state)
    rows = make_records(tokenizer)
    train = encode_records(rows["train"], tokenizer, 256)
    valid = encode_records(rows["validation"], tokenizer, 256)
    model, loaded_tok = load_generator(BASE, "cuda" if torch.cuda.is_available() else "cpu")
    assert model.training is False and loaded_tok.vocab_size == tokenizer.vocab_size
    samples = requests()
    raw = []
    for item in samples:
        old_prompt = prompt_for(item)
        torch.manual_seed(item["seed"])
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(item["seed"])
        text = generate_text(model, loaded_tok, old_prompt, 160, 0.7, 20, "[FIM]")
        raw.append({"request": item, "model": "bpe_specialized_stage11_4", "prompt": old_prompt,
                    "seed": item["seed"], "temperature": 0.7, "top_k": 20,
                    "max_new_tokens": 160, "raw_output": text})
    write_json(RUN / "baseline_bpe_generations.json", raw)
    # Same requests and per-request seeds through trained, random-weight and
    # uniform/symbolic intent selection; generated prose is symbolic in all 3.
    hybrid = QuestForgeHybrid(load_planner(PLANNER))
    comparisons = []
    for item in samples:
        for mode in ("neural", "random_weights", "uniform"):
            req = MissionRequest(item["theme"], item["type"], item["difficulty"],
                                 item["description"], item["universe"], "", item["seed"])
            try:
                result = hybrid.generate_one(req, mode=mode)
                comparisons.append({"request_id":item["id"], "mode":mode,
                                    "seed":item["seed"], "raw_output":result["text"],
                                    "intent":result["plan"].get("intent"),
                                    "probabilities":result["neural_intent_probabilities"],
                                    "validation":result["validation"]})
            except Exception as exc:
                comparisons.append({"request_id":item["id"], "mode":mode,
                                    "seed":item["seed"], "error":repr(exc)})
    write_json(RUN / "hybrid_mode_comparison.json", comparisons)
    summary = {"dataset_counts": {s: len(rows[s]) for s in rows},
               "encoded_fit_counts": {"train":len(train),"validation":len(valid)},
               "excluded_over_block_size": {"train":len(rows['train'])-len(train),"validation":len(rows['validation'])-len(valid)},
               "tokenizer_vocab":tokenizer.vocab_size,"tokenizer_version":tok_state.get("version"),
               "model_params":sum(p.numel() for p in model.parameters()),
               "model_device":str(next(model.parameters()).device),"block_size":model.block_size,
               "base_checkpoint_sha256":hashlib.sha256(BASE.read_bytes()).hexdigest(),
               "held_out_requests":samples,
               "instruction_tokens_train_median":statistics.median(len(tokenizer.encode(r['prompt'])) for r in rows['train']),
               "instruction_target_total_median":statistics.median(len(tokenizer.encode(r['prompt']+r['target'])) for r in rows['train'])}
    write_json(RUN / "baseline_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


def train_probe(steps: int, seed: int):
    RUN.mkdir(parents=True, exist_ok=True)
    tokenizer = ByteBPETokenizer.from_state(json.loads(TOKENIZER.read_text(encoding="utf-8")))
    rows = make_records(tokenizer)
    train_all = encode_records(rows["train"], tokenizer, 256)
    valid_all = encode_records(rows["validation"], tokenizer, 256)
    if not train_all or not valid_all: raise RuntimeError("Sem pares que caibam na janela.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = load_checkpoint(BASE, map_location=device, restore_optimizer=False)
    model = state.model
    cfg = TrainingConfig(batch_size=4, block_size=model.block_size, learning_rate=1e-5,
                         max_iters=steps, eval_interval=25, eval_iters=1, weight_decay=0.01,
                         grad_clip=1.0, seed=seed, dropout=0.1, n_embd=model.n_embd,
                         n_head=8, n_layer=6, vocab_size=model.vocab_size,
                         tie_embeddings=True, device=device)
    random.seed(seed); torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed); torch.cuda.reset_peak_memory_stats()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    model.train()
    history=[]; start=time.perf_counter(); peak_grad=0.0
    init_train=evaluate(model,train_all,device); init_val=evaluate(model,valid_all,device)
    history.append({"step":0,"train_loss":init_train["loss"],"validation_loss":init_val["loss"],"elapsed_seconds":0.0})
    best_validation=init_val["loss"]
    best_step=0
    best_model_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    best_optimizer_state=copy.deepcopy(opt.state_dict())
    stale_evaluations=0
    actual_steps=steps
    for step in range(1, steps+1):
        ids=torch.randint(len(train_all),(cfg.batch_size,),generator=gen).tolist()
        x,y=batch(train_all,ids,device)
        opt.zero_grad(set_to_none=True)
        _,loss=model(x,y)
        if not torch.isfinite(loss): raise RuntimeError(f"Loss não finita no passo {step}: {loss.item()}")
        loss.backward()
        norms=[float(p.grad.detach().norm(2)) for p in model.parameters() if p.grad is not None]
        peak_grad=max(peak_grad,max(norms,default=0.0))
        torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.grad_clip)
        opt.step()
        if step % 25 == 0 or step == steps:
            tr=evaluate(model,train_all,device); va=evaluate(model,valid_all,device)
            rec={"step":step,"train_loss":tr["loss"],"validation_loss":va["loss"],
                 "elapsed_seconds":time.perf_counter()-start,
                 "cuda_peak_bytes":torch.cuda.max_memory_allocated() if device.type=="cuda" else 0}
            history.append(rec); print(json.dumps(rec),flush=True)
            if va["loss"] < best_validation - 1e-4:
                best_validation=va["loss"]
                best_step=step
                best_model_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                best_optimizer_state=copy.deepcopy(opt.state_dict())
                stale_evaluations=0
            else:
                stale_evaluations+=1
            if stale_evaluations >= 8:
                actual_steps=step
                print(json.dumps({"early_stop":True,"at_step":step,"best_step":best_step}),flush=True)
                break
    elapsed=time.perf_counter()-start
    if not any(x > 0 for x in [peak_grad]): raise RuntimeError("Gradientes ausentes.")
    cfg_out={k:(str(v) if isinstance(v,(torch.device,torch.dtype)) else v) for k,v in cfg.__dict__.items()}
    model.load_state_dict(best_model_state)
    opt.load_state_dict(best_optimizer_state)
    target=RUN/"checkpoints"/f"minigpt_instruction_pilot_context_fields_{steps:04d}.pt"
    if target.exists(): raise FileExistsError(f"Checkpoint experimental já existe: {target}")
    save_checkpoint(target,model,opt,best_step,cfg,history,tokenizer.to_state(),capture_rng_state(generators={"data":gen}))
    model.eval()
    loaded, loaded_tok=load_generator(target,device)
    samples=requests(); raw=[]
    for item in samples:
        prompt=prompt_for(item)
        torch.manual_seed(item["seed"])
        if device.type=="cuda":torch.cuda.manual_seed_all(item["seed"])
        text=generate_text(loaded,loaded_tok,prompt,160,0.7,20,"[FIM]")
        raw.append({"request":item,"model":"minigpt_instruction_pilot","checkpoint":str(target.relative_to(ROOT)),
                    "seed":item["seed"],"temperature":0.7,"top_k":20,"max_new_tokens":160,
                    "raw_output":text,"prompt":prompt})
    write_json(RUN/"pilot_generations.json",raw)
    metrics={"base_checkpoint":str(BASE.relative_to(ROOT)),"base_sha256":hashlib.sha256(BASE.read_bytes()).hexdigest(),
             "new_checkpoint":str(target.relative_to(ROOT)),"new_sha256":hashlib.sha256(target.read_bytes()).hexdigest(),
             "requested_steps":steps,"actual_steps":actual_steps,"best_step":best_step,"device":str(device),"parameter_count":sum(p.numel() for p in loaded.parameters()),
             "tokenizer_version":tokenizer.to_state().get("version"),"vocab_size":tokenizer.vocab_size,
             "train_rows":len(rows["train"]),"validation_rows":len(rows["validation"]),
             "train_rows_fitting_window":len(train_all),"validation_rows_fitting_window":len(valid_all),
             "baseline_train_loss":init_train["loss"],"baseline_validation_loss":init_val["loss"],
             "final_train_loss":history[-1]["train_loss"],"final_validation_loss":history[-1]["validation_loss"],
             "gradient_nonzero_max_norm":peak_grad,"elapsed_seconds":elapsed,
             "seconds_per_update":elapsed/max(1,actual_steps),"estimated_tokens_per_update":cfg.batch_size*statistics.median(len(x)-1 for x,_ in train_all),
             "peak_cuda_memory_bytes":torch.cuda.max_memory_allocated() if device.type=="cuda" else 0,
             "history":history,"config":cfg_out,
             "early_stopping":{"patience_evaluations":8,"minimum_validation_improvement":1e-4},
             "note":"Controlled instruction-conditioning probe; source training/validation records only; held-out prompt set was not used for updates; test split not read."}
    write_json(RUN/"pilot_metrics.json",metrics)
    print(json.dumps({k:v for k,v in metrics.items() if k!="history"},ensure_ascii=False))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=("baseline","train"))
    parser.add_argument("--steps",type=int,default=200)
    parser.add_argument("--seed",type=int,default=152026)
    parser.add_argument("--output-dir",type=Path,help="diretório isolado para os novos artefatos; use um caminho ainda vazio")
    args=parser.parse_args()
    if args.output_dir is not None:
        global RUN
        RUN=args.output_dir.resolve()
    if args.command=="baseline":baseline()
    else:train_probe(args.steps,args.seed)

if __name__=="__main__": main()
