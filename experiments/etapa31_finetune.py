"""Offline V4-A plan-conditioned mission fine-tuning experiment.

Reads authored train/validation JSONL only. Never opens the reserved test split,
never changes a parent checkpoint, and never injects symbolic mission answers
into a neural evaluation output.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.generation.validation import FIELD_TAGS, validate_generated_quest
from backend.hybrid.combinatorial_planner import _agreement_error
from backend.hybrid.semantic_planner import classify_type
from backend.model.architecture_presets import V4_A
from backend.training.byte_bpe import ByteBPETokenizer
from backend.training.conditioned import encode_conditioned_example, collate_conditioned

PILOT = ROOT / "dataset/processed/v4/etapa_17_5_pilot_2026-11-29_20261129_124738"
MISSION_DIR = PILOT / "supervised/authored_missions"
TOKENIZER_PATH = ROOT / "artifacts/etapa_11_4_2026-11-26/tokenizer_bpe_4096.json"
PARENT = ROOT / "artifacts/etapa_19_21_run_2026-11-29/21_missions/checkpoints/21_missions_best_00001200.pt"
TAGS = tuple(FIELD_TAGS)
FIELDS_TO_REALIZE = TAGS
FIM = 264
SPECIAL_IDS = set(range(256, 265))
PROMPT_VERSION = "structured-causal-plan-v1"
INTENT_FOR_TYPE = {
    "exploracao": "explorar", "combate": "impedir", "investigacao": "investigar",
    "sobrevivencia": "proteger", "diplomacia": "negociar",
    "organizacao": "criar", "protecao": "proteger",
}
STOPWORDS = {"um", "uma", "uns", "umas", "o", "a", "os", "as", "de", "do", "da", "dos", "das",
             "em", "no", "na", "nos", "nas", "por", "para", "com", "e", "ou", "que", "se", "ao",
             "aos", "foi", "era", "estava", "estao", "entre", "sobre", "durante", "quando", "onde"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_tokenizer():
    state = json.loads(TOKENIZER_PATH.read_text(encoding="utf-8"))
    tokenizer = ByteBPETokenizer.from_state(state)
    if tokenizer.vocab_size != 4096 or tokenizer.special_ids.get("[FIM]") != FIM:
        raise ValueError("Tokenizer V4-A incompatível")
    return tokenizer, sha256(TOKENIZER_PATH)


def parse_response(text: str) -> dict[str, str]:
    checked = validate_generated_quest(text)
    if not checked["valid"]:
        raise ValueError(f"Missão autoral estruturalmente inválida: {checked['errors']}")
    return checked["fields"]


def entities_from_event(event: str) -> list[str]:
    """Conservative anchors from the scenario text; no target answer fields read."""
    words = re.findall(r"[^\W_]+(?:[-'][^\W_]+)*", event, flags=re.UNICODE)
    candidates: list[str] = []
    # Proper names beyond sentence-initial determiners.
    proper = []
    for index, word in enumerate(words):
        if index == 0 or word.casefold() in {"um", "uma", "o", "a", "os", "as", "no", "na", "em"}:
            continue
        if len(word) > 2 and word[0].isupper():
            proper.append(word)
    candidates.extend(proper)
    seen = set()
    result = []
    for item in candidates:
        key = item.casefold()
        if key not in seen:
            seen.add(key); result.append(item)
    return result[:2]


def planning_representation(theme: str, mission_type: str, difficulty: str, event: str) -> dict:
    semantic_type = classify_type(mission_type) or ""
    intent = INTENT_FOR_TYPE.get(semantic_type, "responder")
    anchors = entities_from_event(event)
    # Causal relations are expressed as constraints, not fabricated answer prose.
    return {"theme": theme, "mission_type": mission_type, "difficulty": difficulty,
        "scenario": theme, "entities": anchors, "event": event.strip(),
        "cause": "não especificada",
        "intent": intent,
        "goal_constraint": f"responder ao acontecimento por meio de uma missão de {mission_type}",
        "obstacle_constraint": "o obstáculo deve dificultar diretamente o objetivo escolhido",
        "consequence_constraint": "o fracasso deve deixar o problema inicial sem resolução",
        "reward_constraint": "a recompensa deve decorrer da resolução verificável da missão"}


def prompt_base(request: dict, plan: dict) -> str:
    entities = ", ".join(plan["entities"]) or "entidades mencionadas no acontecimento"
    return (f"Missão PT-BR; preserve fatos. Tema={plan['theme']}; tipo={plan['mission_type']}; "
        f"dificuldade={plan['difficulty']}; entidades={entities}. Evento: {plan['event']}\n"
        f"Plano: intenção {plan['intent']}; causa não especificada; objetivo responde ao evento; "
        "obstáculo impede o objetivo; recompensa decorre do êxito.\n")


def full_prompt(request: dict, plan: dict) -> str:
    return prompt_base(request, plan) + "RESPONSE:\n"


def field_prompt(request: dict, plan: dict, tag: str, prior: dict[str, str]) -> str:
    needed = {"OBJETIVO": ("CONTEXTO",), "OBSTACULO": ("OBJETIVO",),
              "RECOMPENSA": ("OBJETIVO", "OBSTACULO")}.get(tag, ())
    previous = "\n".join(f"[{name}] {prior[name]}" for name in needed if name in prior)
    return (prompt_base(request, plan) + f"CAMPO_ATUAL={tag}\n"
        + (f"CAMPOS_JA_REALIZADOS:\n{previous}\n" if previous else "") + "RESPONSE:\n")


def read_allowed_rows() -> dict[str, list[dict]]:
    # Deliberately only opens train.jsonl and validation.jsonl. No test path is resolved.
    output = {}
    for split in ("train", "validation"):
        path = MISSION_DIR / f"{split}.jsonl"
        output[split] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if any(row.get("split") != split for row in output[split]):
            raise ValueError(f"Rótulo de split divergente em {path}")
    train_families = {r["family"] for r in output["train"]}
    val_families = {r["family"] for r in output["validation"]}
    if train_families & val_families:
        raise ValueError("Vazamento de família entre treino e validação")
    return output


def make_examples(rows: list[dict], tokenizer, mode: str, split: str) -> tuple[list, dict]:
    encoded = []
    total_target = total_input = max_sequence = 0
    row_ids = set()
    for row in rows:
        fields = parse_response(row["response"])
        request = {"theme": fields["TEMA"], "mission_type": fields["TIPO"], "difficulty": fields["DIFICULDADE"]}
        plan = planning_representation(request["theme"], request["mission_type"], request["difficulty"], fields["CONTEXTO"])
        row_id = row["source_record"]
        row_ids.add(row_id)
        if mode == "integral":
            prompt = full_prompt(request, plan)
            for key in ("OBJETIVO", "OBSTACULO", "RECOMPENSA"):
                if fields[key].strip() and fields[key] in prompt:
                    raise ValueError(f"Resposta {key} vazou para prompt de {row_id}")
            if row["response"] in prompt:
                raise ValueError(f"Resposta integral vazou para prompt de {row_id}")
            items = [("MISSION", prompt, row["response"])]
        else:
            items = []
            prior: dict[str, str] = {}
            for tag in TAGS:
                prompt = field_prompt(request, plan, tag, prior)
                # Request metadata and the event/context are intentional plan
                # inputs; the remaining current target and all future fields stay hidden.
                if tag not in {"TEMA", "DIFICULDADE", "TIPO", "CONTEXTO"} and fields[tag] in prompt:
                    raise ValueError(f"Alvo atual {tag} vazou para prompt de {row_id}")
                if row["response"] in prompt:
                    raise ValueError(f"Resposta integral vazou para prompt de {row_id}")
                items.append((tag, prompt, fields[tag] + "\n[FIM]"))
                prior[tag] = fields[tag]
        for label, prompt, target in items:
            ex = encode_conditioned_example(f"{split}:{row_id}:{label}", mode, prompt, target,
                                            tokenizer.encode, 512)
            encoded.append(ex)
            total_input += ex.input_tokens
            total_target += ex.target_tokens
            max_sequence = max(max_sequence, len(ex.token_ids) - 1)
    return encoded, {"source_rows": len(rows), "unique_source_records": len(row_ids),
        "encoded_examples": len(encoded), "input_tokens": total_input, "target_tokens": total_target,
        "all_tokens": total_input + total_target, "max_sequence_tokens": max_sequence,
        "target_loss_only": True, "max_context": 512}


def _batch(examples, indices, device):
    return collate_conditioned(examples, indices, device)


def evaluate_loss(model, examples, device, batch_size=4) -> float:
    model.eval(); losses=[]
    with torch.inference_mode():
        for start in range(0, len(examples), batch_size):
            ids = list(range(start, min(start + batch_size, len(examples))))
            x, y = _batch(examples, ids, device)
            logits, _ = model(x)
            losses.append(float(F.cross_entropy(logits.float().reshape(-1, model.vocab_size),
                y.reshape(-1), ignore_index=-100).item()))
    model.train()
    return statistics.mean(losses) if losses else float("nan")


def sample_logits(model, seq, emitted, rng, *, temperature=.7, top_k=40, top_p=None,
                  repetition=1.0, ban_special=False):
    logits, _ = model(seq[:, -model.block_size:])
    logits = logits[0, -1].float() / max(temperature, 1e-5)
    if repetition != 1:
        for token in set(emitted):
            if token not in SPECIAL_IDS:
                logits[token] = logits[token] * repetition if logits[token] < 0 else logits[token] / repetition
    if ban_special:
        logits[list(SPECIAL_IDS)] = -torch.inf
    if top_k:
        threshold = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits[logits < threshold] = -torch.inf
    if top_p is not None:
        vals, ids = torch.sort(logits, descending=True)
        probs = torch.softmax(vals, -1)
        remove = torch.cumsum(probs, -1) - probs > top_p
        logits[ids[remove]] = -torch.inf
    return int(torch.multinomial(torch.softmax(logits, -1), 1, generator=rng).item())


def generate_raw(model, tokenizer, prompt: str, seed: int, *, max_new=256, constrained=False,
                 temperature=.7, top_k=40, top_p=None, repetition=1.0):
    ids = tokenizer.encode(prompt)
    if len(ids) >= 512:
        return "", {"prompt_tokens": len(ids), "generated_tokens": 0, "model_positions": 0,
            "latency_seconds": 0.0, "error": "prompt_exceeds_512"}
    max_new = min(max_new, 512-len(ids))
    device = next(model.parameters()).device
    seq = torch.tensor([ids], dtype=torch.long, device=device)
    rng = torch.Generator(device=device).manual_seed(int(seed))
    output=[]; positions=0; t0=time.perf_counter()
    if constrained:
        overhead = sum(len(tokenizer.encode(f"[{tag}] ")) for tag in TAGS) + len(TAGS) + 1
        per_field = max(1, (max_new-overhead)//len(TAGS))
        for tag in TAGS:
            prefix_ids = tokenizer.encode(f"[{tag}] ")
            for token in prefix_ids:
                output.append(token); seq=torch.cat((seq,torch.tensor([[token]],device=device)),1)
            n=0
            while n < per_field:
                positions += seq.size(1)
                token=sample_logits(model,seq,output,rng,temperature=temperature,top_k=top_k,
                    top_p=top_p,repetition=repetition,ban_special=True)
                output.append(token);seq=torch.cat((seq,torch.tensor([[token]],device=device)),1)
                if token == 10: break
                n += 1
            if not output or output[-1] != 10:
                output.append(10);seq=torch.cat((seq,torch.tensor([[10]],device=device)),1)
        fim=tokenizer.encode("[FIM]")
        for token in fim:
            if len(output)<max_new:
                output.append(token);seq=torch.cat((seq,torch.tensor([[token]],device=device)),1)
    else:
        for _ in range(max_new):
            positions += seq.size(1)
            token=sample_logits(model,seq,output,rng,temperature=temperature,top_k=top_k,
                top_p=top_p,repetition=repetition)
            output.append(token);seq=torch.cat((seq,torch.tensor([[token]],device=device)),1)
            if token==FIM: break
    if device.type=="cuda":torch.cuda.synchronize(device)
    return tokenizer.decode(output), {"prompt_tokens":len(ids),"generated_tokens":len(output),
        "model_positions":positions,"latency_seconds":time.perf_counter()-t0,
        "context_respected":len(ids)+len(output)<=512,"fim_emitted":FIM in output}


def anchor_scores(fields: dict, plan: dict) -> dict:
    anchors=[a.casefold() for a in plan["entities"] if len(a)>2]
    if not anchors: anchors=[w.casefold() for w in re.findall(r"[^\W_]+",plan["event"],re.UNICODE) if len(w)>5][:3]
    objective=fields.get("OBJETIVO","").casefold(); obstacle=fields.get("OBSTACULO","").casefold(); reward=fields.get("RECOMPENSA","").casefold()
    return {"objective_anchor":any(a in objective for a in anchors),
        "obstacle_anchor":any(a in obstacle for a in anchors),"reward_anchor":any(a in reward for a in anchors)}


def validate_generated(raw: str, request: dict, plan: dict) -> dict:
    checked=validate_generated_quest(raw)
    fields=checked.get("fields",{})
    errors=list(checked.get("errors",[]))
    for tag,key in (("TEMA","theme"),("TIPO","mission_type"),("DIFICULDADE","difficulty")):
        if fields.get(tag,"").strip().casefold()!=request[key].strip().casefold():errors.append(f"{tag.lower()}_mismatch")
    prose=" ".join(fields.get(k,"") for k in TAGS[3:7]+(TAGS[7],))
    if "\ufffd" in prose:errors.append("invalid_utf8_replacement")
    if _agreement_error(prose):errors.append("agreement_or_interpolation_error")
    if any(re.search(r"\b([\wÀ-ÿ]+)(?:\s+\1){1,}\b",fields.get(k,""),re.I) for k in TAGS[3:]):errors.append("repeated_word")
    anchors=anchor_scores(fields,plan)
    return {"valid_schema":bool(checked["valid"]),"errors":sorted(set(errors)),"fields":fields,
        "request_labels_exact":not any(x.endswith("_mismatch") for x in errors),"anchor_scores":anchors,
        "candidate_accepted":bool(checked["valid"] and not errors and all(anchors.values()))}


def inference_for_row(model, tokenizer, row, mode, *, constrained=False, seed=7000, **decode):
    fields_gold=parse_response(row["response"])
    request={"theme":fields_gold["TEMA"],"mission_type":fields_gold["TIPO"],"difficulty":fields_gold["DIFICULDADE"]}
    plan=planning_representation(request["theme"],request["mission_type"],request["difficulty"],fields_gold["CONTEXTO"])
    if mode=="integral":
        raw,stats=generate_raw(model,tokenizer,full_prompt(request,plan),seed,constrained=constrained,**decode)
        result=validate_generated(raw,request,plan)
        return {"raw_neural":raw,"stats":stats,**result}
    values={};raw_fields={};stats_all=[]
    for index,tag in enumerate(TAGS):
        prompt=field_prompt(request,plan,tag,values)
        raw,stats=generate_raw(model,tokenizer,prompt,seed+index,max_new=64,**decode)
        value_lines=raw.split("[FIM]",1)[0].strip().splitlines()
        value=value_lines[0].strip() if value_lines else ""
        values[tag]=value;raw_fields[tag]=raw;stats_all.append(stats)
    serialized="\n".join(f"[{tag}] {values.get(tag,'')}" for tag in TAGS)+"\n[FIM]"
    result=validate_generated(serialized,request,plan)
    return {"raw_neural":raw_fields,"stats":stats_all,**result}


def controlled_overfit(parent_state, tokenizer, all_examples, device, mode: str) -> dict:
    # In-memory copy only; no checkpoint or optimizer state is written.
    small=all_examples[:32] if mode=="fieldwise" else all_examples[:8]
    model=V4_A.build().to(device);model.load_state_dict(parent_state["model_state_dict"],strict=True);model.train()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=0.0)
    before=evaluate_loss(model,small,device,batch_size=4)
    tracked=next(model.parameters());original=tracked.detach().clone();grad_norm=0.0
    for step in range(12):
        ids=[(step*4+i)%len(small) for i in range(min(4,len(small)))]
        x,y=_batch(small,ids,device);opt.zero_grad(set_to_none=True)
        logits,_=model(x);loss=F.cross_entropy(logits.float().reshape(-1,model.vocab_size),y.reshape(-1),ignore_index=-100)
        loss.backward();grad_norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.0).item());opt.step()
    after=evaluate_loss(model,small,device,batch_size=4)
    delta=float((tracked.detach()-original).abs().max().item())
    result={"mode":mode,"examples":len(small),"updates":12,"loss_before":before,"loss_after":after,
        "loss_decreased":after<before,"last_gradient_norm":grad_norm,"weight_max_abs_delta":delta,
        "weights_updated":delta>0,"checkpoint_written":False}
    del model,opt
    if device.type=="cuda":torch.cuda.empty_cache()
    return result


def train_mode(mode: str, train_examples, val_examples, train_rows, val_rows, parent_state,
               tokenizer, device, out_dir: Path, *, seed=31031, lr=5e-5,
               token_budget=50000, max_updates=240, eval_every=20, generation_eval_every=40,
               patience=5):
    stage_dir=out_dir/mode;stage_dir.mkdir(parents=True,exist_ok=True)
    model=V4_A.build().to(device);model.load_state_dict(parent_state["model_state_dict"],strict=True)
    model.train();optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=.01)
    rng=random.Random(seed+(0 if mode=="integral" else 1))
    updates=max(1,min(max_updates,math.ceil(token_budget/(max(1,statistics.mean(x.target_tokens for x in train_examples))*4))))
    def lr_scale(step):
        warm=max(1,int(updates*.04))
        if step<warm:return (step+1)/warm
        return max(.1,.5*(1+math.cos(math.pi*min(1,(step-warm)/max(1,updates-warm)))))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_scale)
    start=time.perf_counter();tokens=0;best_val=float("inf");no_improve=0;step=0
    progress=[];gen_best=(-1,-1,-1,-float("inf"));best_gen_path=None;best_loss_path=None
    if device.type=="cuda":torch.cuda.reset_peak_memory_stats(device)
    fixed_indices=list(range(min(4,len(val_rows))))
    while tokens<token_budget and step<updates:
        ids=[rng.randrange(len(train_examples)) for _ in range(4)]
        x,y=_batch(train_examples,ids,device);optimizer.zero_grad(set_to_none=True)
        logits,_=model(x);loss=F.cross_entropy(logits.float().reshape(-1,model.vocab_size),y.reshape(-1),ignore_index=-100)
        if not torch.isfinite(loss):raise FloatingPointError(f"loss non-finita {mode}/{step}")
        loss.backward();grad_norm=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.0).item())
        if not math.isfinite(grad_norm):raise FloatingPointError(f"gradiente não finito {mode}/{step}")
        optimizer.step();scheduler.step();step+=1
        target_count=int((y!=-100).sum().item());tokens+=target_count
        row={"step":step,"tokens_seen":tokens,"train_loss":float(loss.detach().item()),
             "grad_norm":grad_norm,"learning_rate":optimizer.param_groups[0]["lr"],"validation_loss":None}
        do_eval=step%eval_every==0 or step==1 or tokens>=token_budget or step==updates
        if do_eval:
            val_loss=evaluate_loss(model,val_examples,device);row["validation_loss"]=val_loss
            if val_loss<best_val-1e-4:
                best_val=val_loss;no_improve=0
                best_loss_path=stage_dir/f"best_loss_step_{step:04d}.pt"
                torch.save({"format":"questforge_v4a_realizer_candidate_v1","architecture":V4_A.to_dict(),
                    "tokenizer_sha256":sha256(TOKENIZER_PATH),"parent_checkpoint_sha256":sha256(PARENT),
                    "prompt_version":PROMPT_VERSION,"realization_mode":mode,"step":step,"tokens_seen":tokens,
                    "validation_loss":val_loss,"learning_rate":lr,"model_state_dict":model.state_dict()},best_loss_path)
                row["best_loss_checkpoint"]=str(best_loss_path.relative_to(ROOT))
            else:no_improve+=1
        do_gen=(step%generation_eval_every==0 or (tokens>=token_budget or step==updates))
        if do_gen:
            model.eval();raw_rows=[];scores=[]
            with torch.inference_mode():
                for j in fixed_indices:
                    row_val=val_rows[j]
                    if mode=="integral":
                        generated=inference_for_row(model,tokenizer,row_val,"integral",constrained=True,seed=50000+j,
                            temperature=.7,top_k=40,top_p=None,repetition=1.0)
                    else:
                        generated=inference_for_row(model,tokenizer,row_val,"fieldwise",seed=50000+j,
                            temperature=.7,top_k=40,top_p=None,repetition=1.0)
                    score=(int(generated["valid_schema"]),int(generated["request_labels_exact"]),
                        sum(generated["anchor_scores"].values()))
                    scores.append(score)
                    raw_rows.append({"source_record":row_val["source_record"],"family":row_val["family"],
                        "seed":50000+j,"generated":generated})
            model.train()
            schema=sum(x[0] for x in scores);labels=sum(x[1] for x in scores);anchors=sum(x[2] for x in scores)
            row["generation_eval"]={"n":len(scores),"schema_valid":schema,"labels_exact":labels,
                "anchor_hits":anchors,"raw_path":f"{mode}/generation_step_{step:04d}.jsonl"}
            (stage_dir/f"generation_step_{step:04d}.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in raw_rows),encoding="utf-8")
            candidate_score=(schema,labels,anchors,-(row["validation_loss"] if row["validation_loss"] is not None else best_val))
            if candidate_score>gen_best:
                gen_best=candidate_score;best_gen_path=stage_dir/f"best_generation_step_{step:04d}.pt"
                torch.save({"format":"questforge_v4a_realizer_candidate_v1","architecture":V4_A.to_dict(),
                    "tokenizer_sha256":sha256(TOKENIZER_PATH),"parent_checkpoint_sha256":sha256(PARENT),
                    "prompt_version":PROMPT_VERSION,"realization_mode":mode,"step":step,"tokens_seen":tokens,
                    "validation_loss":row["validation_loss"] if row["validation_loss"] is not None else best_val,
                    "generation_score":candidate_score,"model_state_dict":model.state_dict()},best_gen_path)
                row["best_generation_checkpoint"]=str(best_gen_path.relative_to(ROOT))
        progress.append(row)
        (stage_dir/"progress.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in progress),encoding="utf-8")
        print(json.dumps({"mode":mode,**row},ensure_ascii=True),flush=True)
        if do_eval and no_improve>=patience:break
    elapsed=time.perf_counter()-start
    final={"mode":mode,"updates":step,"tokens_seen":tokens,"elapsed_seconds":elapsed,
        "validation_loss_initial":progress[0].get("validation_loss"),
        "validation_loss_best":best_val,"best_by_loss":str(best_loss_path.relative_to(ROOT)) if best_loss_path else None,
        "best_by_generation":str(best_gen_path.relative_to(ROOT)) if best_gen_path else None,
        "generation_score":gen_best,"early_stop_evaluations_without_loss_gain":no_improve,
        "peak_cuda_memory_bytes":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else 0,
        "learning_rate":lr,"batch_size":4,"context":512,"optimizer":"AdamW","weight_decay":.01,
        "gradient_clip":1.0,"updates_max":updates,"supervised_token_budget":token_budget,
        "epochs_equivalent":tokens/max(1,sum(x.target_tokens for x in train_examples))}
    (stage_dir/"training_summary.json").write_text(json.dumps(final,ensure_ascii=False,indent=2),encoding="utf-8")
    del model,optimizer,scheduler
    if device.type=="cuda":torch.cuda.empty_cache()
    return final


def final_evaluation(model, tokenizer, rows, mode, strategy, output, *, seed_base=61000,
                    decode_grid=None):
    model.eval(); records=[]
    for i,row in enumerate(rows):
        seed=seed_base+i
        if strategy=="integral_grid":
            for config in (decode_grid or [{"temperature":.7,"top_k":40,"top_p":None,"repetition":1.0}]):
                gen=inference_for_row(model,tokenizer,row,"integral",constrained=False,seed=seed,**config)
                records.append({"strategy":"integral_free","decode":config,"seed":seed,
                    "source_record":row["source_record"],"family":row["family"],"generated":gen})
        elif strategy=="integral_constrained":
            gen=inference_for_row(model,tokenizer,row,"integral",constrained=True,seed=seed,
                temperature=.7,top_k=40,top_p=None,repetition=1.0)
            records.append({"strategy":"integral_constrained","seed":seed,
                "source_record":row["source_record"],"family":row["family"],"generated":gen})
        else:
            gen=inference_for_row(model,tokenizer,row,"fieldwise",seed=seed,
                temperature=.7,top_k=40,top_p=None,repetition=1.0)
            records.append({"strategy":"fieldwise","seed":seed,
                "source_record":row["source_record"],"family":row["family"],"generated":gen})
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records),encoding="utf-8")
    n=len(records);texts=[json.dumps(r["generated"].get("fields",{}),sort_keys=True,ensure_ascii=False) for r in records]
    summary={"mode":mode,"strategy":strategy,"n":n,
        "schema_valid":sum(r["generated"]["valid_schema"] for r in records),
        "request_labels_exact":sum(r["generated"]["request_labels_exact"] for r in records),
        "candidate_accepted":sum(r["generated"]["candidate_accepted"] for r in records),
        "fallback_count":0,"transformer_outputs":n,
        "distinct_generated_fields":len(set(texts)),"exact_repeats":n-len(set(texts)),
        "mean_latency_seconds":statistics.mean(sum(s.get("latency_seconds",0) for s in (r["generated"]["stats"] if isinstance(r["generated"]["stats"],list) else [r["generated"]["stats"]])) for r in records) if records else 0,
        "median_model_positions":int(statistics.median(sum(s.get("model_positions",0) for s in (r["generated"]["stats"] if isinstance(r["generated"]["stats"],list) else [r["generated"]["stats"]])) for r in records)) if records else 0,
        "anchor_hit_counts":{key:sum(bool(r["generated"]["anchor_scores"].get(key)) for r in records) for key in ("objective_anchor","obstacle_anchor","reward_anchor")},
        "raw_path":str(output.relative_to(ROOT))}
    model.train()
    return summary


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--run-dir",type=Path,default=ROOT/"artifacts/etapa_31_finetune/run_2026-11-30")
    parser.add_argument("--mode",choices=("both","integral","fieldwise"),default="both")
    parser.add_argument("--token-budget",type=int,default=50000)
    parser.add_argument("--max-updates",type=int,default=240)
    parser.add_argument("--eval-every",type=int,default=20)
    parser.add_argument("--generation-eval-every",type=int,default=40)
    parser.add_argument("--patience",type=int,default=5)
    parser.add_argument("--skip-overfit",action="store_true")
    args=parser.parse_args()
    run_dir=args.run_dir if args.run_dir.is_absolute() else ROOT/args.run_dir
    run_dir=run_dir.resolve()
    if ROOT/"artifacts" not in run_dir.parents:parser.error("run-dir precisa ficar em artifacts/")
    if run_dir.exists() and any(run_dir.iterdir()):parser.error("run-dir já contém arquivos; escolha diretório novo")
    run_dir.mkdir(parents=True,exist_ok=True)
    device=torch.device(args.device)
    if device.type=="cuda" and not torch.cuda.is_available():parser.error("CUDA indisponível")
    random.seed(31031);torch.manual_seed(31031)
    if device.type=="cuda":torch.cuda.manual_seed_all(31031)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    tokenizer,tokenizer_sha=load_tokenizer()
    parent_sha=sha256(PARENT)
    if not PARENT.is_file():raise FileNotFoundError(PARENT)
    state=torch.load(PARENT,map_location="cpu",weights_only=False)
    if state.get("architecture")!=V4_A.to_dict() or state.get("tokenizer_sha256")!=tokenizer_sha:
        raise ValueError("Checkpoint pai incompatível com V4-A/tokenizer")
    rows=read_allowed_rows()
    modes=[args.mode] if args.mode!="both" else ["integral","fieldwise"]
    prepared={}
    data_meta={"train_rows":len(rows["train"]),"validation_rows":len(rows["validation"]),
        "train_families":len({r['family'] for r in rows['train']}),
        "validation_families":len({r['family'] for r in rows['validation']}),
        "train_validation_family_overlap":0,"reserved_test_rows_opened":0,
        "source_manifest_sha256":sha256(PILOT/"source_manifest.json"),
        "mission_train_sha256":sha256(MISSION_DIR/"train.jsonl"),
        "mission_validation_sha256":sha256(MISSION_DIR/"validation.jsonl"),
        "tokenizer_sha256":tokenizer_sha,"parent_checkpoint":str(PARENT.relative_to(ROOT)),
        "parent_checkpoint_sha256":parent_sha,"prompt_version":PROMPT_VERSION}
    for mode in modes:
        train,train_stats=make_examples(rows["train"],tokenizer,mode,"train")
        val,val_stats=make_examples(rows["validation"],tokenizer,mode,"validation")
        prepared[mode]=(train,val)
        data_meta[mode]={"train":train_stats,"validation":val_stats}
    (run_dir/"dataset_manifest.json").write_text(json.dumps(data_meta,ensure_ascii=False,indent=2),encoding="utf-8")
    if not args.skip_overfit:
        overfit={mode:controlled_overfit(state,tokenizer,prepared[mode][0],device,mode) for mode in modes}
        (run_dir/"controlled_learning.json").write_text(json.dumps(overfit,ensure_ascii=False,indent=2),encoding="utf-8")
        if any(not x["loss_decreased"] or not x["weights_updated"] for x in overfit.values()):
            raise RuntimeError("Teste de capacidade de aprendizado não confirmou gradiente/atualização")
    summaries=[]
    for mode in modes:
        train,val=prepared[mode]
        summaries.append(train_mode(mode,train,val,rows["train"],rows["validation"],state,
            tokenizer,device,run_dir,token_budget=args.token_budget,max_updates=args.max_updates,
            eval_every=args.eval_every,generation_eval_every=args.generation_eval_every,patience=args.patience))
    (run_dir/"overall_training_summary.json").write_text(json.dumps({"data":data_meta,"modes":summaries,
        "parent_checkpoint_hash_after":sha256(PARENT),"parent_checkpoint_unchanged":sha256(PARENT)==parent_sha,
        "gpu":torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU"},ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summaries,ensure_ascii=True,indent=2),flush=True)


if __name__=="__main__":
    main()
