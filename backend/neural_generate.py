"""Experimental V4-A realization of a structured plan, with explicit provenance."""
from __future__ import annotations

import re
import unicodedata
import time

import torch

from backend.generation.validation import FIELD_TAGS, validate_generated_quest
from backend.hybrid.combinatorial_planner import _agreement_error

FIM = 264
SPECIAL_IDS = set(range(256, 265))
VALUE_FIELDS = tuple(FIELD_TAGS[3:])
_STOP = {"intencao","intenção","evento","alvo","local","obstaculo","obstáculo","risco","nao","não",
         "especificado","especificada","baixo","baixa","reversivel","reversível","para","com","uma","um",
         "dos","das","sobre","entre","por","sem","que","das","dos","ativo","ativa"}


def _words(value: str) -> set[str]:
    text=unicodedata.normalize("NFD",str(value).casefold())
    text="".join(ch for ch in text if unicodedata.category(ch)!="Mn")
    return {w for w in re.findall(r"[a-z0-9]+",text) if len(w)>=4 and w not in _STOP}


def _plan_values(prompt: str) -> dict[str,str]:
    match=re.search(r"\[PLANO\]\s*(.*)",prompt,re.S)
    text=match.group(1) if match else ""
    def canonical(value: str) -> str:
        decomposed=unicodedata.normalize("NFD",value.casefold())
        return "".join(ch for ch in decomposed if unicodedata.category(ch)!="Mn").strip()
    labels={"intencao":"intent","intent":"intent","evento":"event","event":"event",
            "alvo":"target","target":"target","local":"location","location":"location",
            "obstaculo":"obstacle","obstacle":"obstacle","risco":"risk","risk":"risk"}
    result={}
    for part in text.split("|"):
        label,separator,value=part.partition(":")
        key=labels.get(canonical(label)) if separator else None
        if key and value.strip(): result[key]=value.strip()
    return result


def semantic_anchor_checks(prompt: str, fields: dict[str,str]) -> dict[str,bool]:
    slots=_plan_values(prompt)
    event_target=_words(slots.get("event","")) | _words(slots.get("target","")) | _words(slots.get("location",""))
    objective=_words(fields.get("OBJETIVO","")); context=_words(fields.get("CONTEXTO",""))
    obstacle=_words(fields.get("OBSTACULO","")); reward=_words(fields.get("RECOMPENSA",""))
    return {"context_anchor":bool(context & event_target),
            "objective_anchor":bool(objective & event_target),
            "obstacle_goal_link":bool(obstacle & objective or obstacle & _words(slots.get("obstacle",""))),
            # Diagnostic only: a reward may be causally earned without sharing
            # a content word with the objective.
            "reward_goal_lexical_link":bool(reward & objective)}


def _next(model, seq, emitted, rng, *, temperature=.7, top_k=40, top_p=.9,
          repetition=1.08, ban_special=False, greedy=False):
    logits, _ = model(seq[:, -model.block_size:])
    logits = logits[0, -1].float() / max(float(temperature), 1e-5)
    if repetition != 1.0:
        for token in set(emitted):
            if token not in SPECIAL_IDS:
                logits[token] = logits[token] * repetition if logits[token] < 0 else logits[token] / repetition
    if ban_special:
        logits[list(SPECIAL_IDS)] = -torch.inf
    if greedy:
        return int(torch.argmax(logits).item())
    if top_k:
        threshold = torch.topk(logits, min(int(top_k), logits.numel())).values[-1]
        logits[logits < threshold] = -torch.inf
    if top_p is not None:
        values, ids = torch.sort(logits, descending=True)
        cumulative = torch.cumsum(torch.softmax(values, -1), -1)
        remove = cumulative - torch.softmax(values, -1) >= float(top_p)
        logits[ids[remove]] = -torch.inf
    return int(torch.multinomial(torch.softmax(logits, -1), 1, generator=rng).item())


def generate_plan_mission(model, tokenizer, prompt: str, request: dict, *, seed: int,
                          mode: str = "integral", temperature=.7, top_k=40,
                          top_p=.9, repetition=1.08, max_new_tokens=256,
                          greedy: bool = False) -> dict:
    """Generate only neural output. No symbolic fallback is performed here."""
    if mode not in {"integral", "fieldwise"}:
        raise ValueError("mode must be integral or fieldwise")
    device = next(model.parameters()).device
    prompt_ids = tokenizer.encode(prompt)
    if len(prompt_ids) >= 512:
        return {"source": "transformer", "accepted": False, "errors": ["prompt_exceeds_context"],
                "fields": {}, "raw_neural": "", "stats": {"prompt_tokens": len(prompt_ids), "generated_tokens": 0}}
    seq = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output=[]; field_stats=[]; rng=torch.Generator(device=device).manual_seed(int(seed)); start=time.perf_counter()
    if mode == "integral":
        cap=min(max_new_tokens, 512-len(prompt_ids))
        for _ in range(cap):
            token=_next(model,seq,output,rng,temperature=temperature,top_k=top_k,top_p=top_p,
                        repetition=repetition,greedy=greedy)
            output.append(token); seq=torch.cat((seq,torch.tensor([[token]],device=device)),1)
            if token == FIM: break
        raw=tokenizer.decode(output)
    else:
        for tag in VALUE_FIELDS:
            prefix=tokenizer.encode(f"[{tag}] ")
            for token in prefix:
                output.append(token); seq=torch.cat((seq,torch.tensor([[token]],device=device)),1)
            t0=time.perf_counter(); count=0
            while count < 64 and seq.size(1) < 511:
                token=_next(model,seq,output,rng,temperature=temperature,top_k=top_k,top_p=top_p,
                            repetition=repetition,ban_special=True,greedy=greedy)
                output.append(token); seq=torch.cat((seq,torch.tensor([[token]],device=device)),1); count+=1
                if token == 10: break
            if not output or output[-1] != 10:
                output.append(10); seq=torch.cat((seq,torch.tensor([[10]],device=device)),1)
            field_stats.append({"field":tag,"tokens":count,"latency_seconds":time.perf_counter()-t0})
        fim_ids=tokenizer.encode("[FIM]")
        for token in fim_ids:
            if seq.size(1) < 512:
                output.append(token); seq=torch.cat((seq,torch.tensor([[token]],device=device)),1)
        raw=tokenizer.decode(output)
    if device.type=="cuda": torch.cuda.synchronize(device)
    fields={"TEMA":request["theme"],"DIFICULDADE":request["difficulty"],"TIPO":request["mission_type"]}
    generated={}
    for index, tag in enumerate(VALUE_FIELDS):
        match=re.search(rf"\[{re.escape(tag)}\]\s*(.*?)(?=\n\[(?:{ '|'.join(map(re.escape, VALUE_FIELDS))}|FIM)\]|\Z)",raw,re.S)
        if match is not None:
            generated[tag]=match.group(1).strip()
    for tag in VALUE_FIELDS:
        if tag in generated: fields[tag]=generated[tag]
    serialized="\n".join(f"[{tag}] {fields.get(tag,'')}" for tag in FIELD_TAGS)+"\n[FIM]"
    checked=validate_generated_quest(serialized)
    errors=list(checked.get("errors",[]))
    prose=" ".join(str(fields.get(k,"")) for k in VALUE_FIELDS)
    if "\ufffd" in prose: errors.append("invalid_utf8_replacement")
    if _agreement_error(prose): errors.append("agreement_or_interpolation_error")
    if any(re.search(r"\b([\wÀ-ÿ]+)(?:\s+\1)+\b",str(fields.get(k,"")),re.I) for k in VALUE_FIELDS): errors.append("repeated_word")
    checks=semantic_anchor_checks(prompt,fields)
    for name in ("context_anchor","objective_anchor","obstacle_goal_link"):
        ok=checks[name]
        if not ok: errors.append(f"{name}_missing")
    errors=sorted(set(errors))
    return {"source":"transformer","schema_valid":bool(checked["valid"]),"semantic_anchor_checks":checks,
       "accepted":bool(checked["valid"] and not errors),"errors":errors,
       "fields":fields,"raw_neural":raw,"stats":{"mode":mode,"seed":int(seed),"prompt_tokens":len(prompt_ids),
       "generated_tokens":len(output),"latency_seconds":time.perf_counter()-start,"context_respected":len(prompt_ids)+len(output)<=512,
       "fim_emitted":FIM in output,"greedy":bool(greedy),"field_stats":field_stats}}
