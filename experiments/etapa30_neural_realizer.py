"""Prototype neural text realization conditioned on existing symbolic plans.

This is an offline experiment only. It never writes model weights or changes
the default QuestForge generator. Raw neural output is kept separate from the
symbolic fallback so evaluation cannot mislabel a fallback as neural text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
from backend.hybrid.neural_model import load_planner
from backend.hybrid.realization import serialize_text
from backend.hybrid.constraints import NarrativePlan
from backend.hybrid.combinatorial_planner import validate_combinatorial_realization
from backend.hybrid.semantic_planner import validate_semantic_realization
from backend.model.architecture_presets import V4_A
from backend.training.byte_bpe import ByteBPETokenizer
from backend.generation.validation import validate_generated_quest
from backend.hybrid.predefined_contexts import CONTEXTS_BY_THEME
from backend.product_scope import MISSION_TYPES, DIFFICULTIES, THEMES

RUN = ROOT / "artifacts/etapa_19_21_run_2026-11-29"
PLANNER_CHECKPOINT = ROOT / "checkpoints/hybrid/narrative_planner_best_v2.pt"
TOKENIZER = ROOT / "artifacts/etapa_11_4_2026-11-26/tokenizer_bpe_4096.json"
STAGES = {
    "pretraining": RUN / "19_pretraining/checkpoints/19_pretraining_best_00011126.pt",
    "instruction": RUN / "20_instruction/checkpoints/20_instruction_best_00002800.pt",
    "missions": RUN / "21_missions/checkpoints/21_missions_best_00001200.pt",
    "missions_final": RUN / "21_missions/checkpoints/21_missions_step_00001269.pt",
}
TAGS = ("TEMA", "DIFICULDADE", "TIPO", "TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA")
SPECIAL = set(range(256, 265))
NL = 10
FIM = 264


def load_tokenizer():
    state = json.loads(TOKENIZER.read_text(encoding="utf-8"))
    tok = ByteBPETokenizer.from_state(state)
    return tok, hashlib.sha256(TOKENIZER.read_bytes()).hexdigest()


def load_checkpoint(path: Path, device: torch.device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("architecture") != V4_A.to_dict():
        raise ValueError(f"Arquitetura incompatível: {path}")
    tok, sha = load_tokenizer()
    if state.get("tokenizer_sha256") != sha or state.get("tokenizer") != tok.to_state():
        raise ValueError(f"Tokenizer incompatível: {path}")
    model = V4_A.build().to(device)
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.eval()
    return model, tok, state


def _next(model, seq, emitted, generator, temperature=.7, top_k=40, top_p=None, repetition=1.0):
    logits, _ = model(seq[:, -model.block_size:])
    logits = logits[0, -1].float() / temperature
    if repetition != 1:
        for tid in set(emitted):
            if tid not in SPECIAL:
                logits[tid] = logits[tid] * repetition if logits[tid] < 0 else logits[tid] / repetition
    if top_k:
        cutoff = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits[logits < cutoff] = -torch.inf
    if top_p is not None:
        values, indices = torch.sort(logits, descending=True)
        remove = torch.cumsum(torch.softmax(values, -1), -1) - torch.softmax(values, -1) > top_p
        logits[indices[remove]] = -torch.inf
    return int(torch.multinomial(torch.softmax(logits, -1), 1, generator=generator).item())


def sample(model, tok, prompt: str, seed: int, max_new_tokens=256, *, constrained=False):
    ids = tok.encode(prompt)
    if len(ids) >= model.block_size:
        return "", {"accepted_window": False, "prompt_tokens": len(ids), "generated_tokens": 0,
                    "latency_seconds": 0.0, "window_trims": 0, "error": "prompt_exceeds_512"}
    max_new_tokens = min(max_new_tokens, model.block_size - len(ids))
    if max_new_tokens <= 0:
        return "", {"accepted_window": False, "prompt_tokens": len(ids), "generated_tokens": 0,
                    "latency_seconds": 0.0, "window_trims": 0, "error": "no_generation_room_in_512"}
    device = next(model.parameters()).device
    seq = torch.tensor([ids], dtype=torch.long, device=device)
    rng = torch.Generator(device=device).manual_seed(int(seed))
    emitted, trims, processed_positions = [], 0, 0
    t0 = time.perf_counter()
    if constrained:
        per_field = max(8, (max_new_tokens - 24) // len(TAGS))
        for tag in TAGS:
            prefix = tok.encode(f"[{tag}] ")
            for token in prefix:
                emitted.append(token); seq = torch.cat((seq, torch.tensor([[token]], device=device)), 1)
            count = 0
            while count < per_field and len(emitted) < max_new_tokens - 3:
                if seq.size(1) >= model.block_size: trims += 1
                processed_positions += seq.size(1)
                tid = _next(model, seq, emitted, rng)
                if tid in SPECIAL:
                    tid = NL
                emitted.append(tid); seq = torch.cat((seq, torch.tensor([[tid]], device=device)), 1)
                if tid == NL: break
                count += 1
            if not emitted or emitted[-1] != NL:
                emitted.append(NL); seq = torch.cat((seq, torch.tensor([[NL]], device=device)), 1)
        for tid in tok.encode("[FIM]"):
            emitted.append(tid); seq = torch.cat((seq, torch.tensor([[tid]], device=device)), 1)
    else:
        for _ in range(max_new_tokens):
            if seq.size(1) >= model.block_size: trims += 1
            processed_positions += seq.size(1)
            tid = _next(model, seq, emitted, rng)
            emitted.append(tid); seq = torch.cat((seq, torch.tensor([[tid]], device=device)), 1)
            if tid == FIM: break
    if device.type == "cuda": torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - t0
    return tok.decode(emitted), {"accepted_window": True, "prompt_tokens": len(ids),
        "generated_tokens": len(emitted), "latency_seconds": elapsed, "window_trims": trims,
        "fim_emitted": FIM in emitted, "processed_token_positions": processed_positions}


def plan_prompt(req: MissionRequest, plan: dict, causal: dict) -> str:
    # Compact labels keep the complete plan inside the original 512-token window.
    rows = [f"TEMA={req.theme}; TIPO={req.mission_type}; DIFICULDADE={req.difficulty}",
        f"EVENTO={plan.get('event','')}", f"CAUSA={causal.get('cause','')}",
        f"INTENCAO={plan.get('intent','')}; ALVO={plan.get('target',plan.get('entity',''))}",
        f"OBJETIVO={plan.get('objective','')}", f"OBSTACULO={plan.get('obstacle','')}",
        f"RECOMPENSA={plan.get('reward','')}",
        f"PLANO_CAUSAL={';'.join(causal.get('causal_route', []))}"]
    if req.description: rows.append(f"DESCRICAO={req.description}")
    if req.universe: rows.append(f"UNIVERSO={req.universe}")
    if req.constraints: rows.append(f"RESTRICOES={req.constraints}")
    return ("TASK=authored_mission_generation\nINSTRUCTION: Realize em PT-BR sem alterar o plano."
        " Use nesta ordem [TEMA], [DIFICULDADE], [TIPO], [TITULO], [CONTEXTO], [OBJETIVO], [OBSTACULO], [RECOMPENSA], [FIM].\n"
        + "\n".join(rows) + "\nRESPONSE:\n")


def field_prompt(tag: str, req: MissionRequest, plan: dict, causal: dict, prior: dict) -> str:
    dependency = {"TITULO": ("intent", "target"), "CONTEXTO": ("event", "actor", "location"),
        "OBJETIVO": ("event", "intent", "target", "objective", "success"),
        "OBSTACULO": ("target", "obstacle", "consequence"),
        "RECOMPENSA": ("target", "reward", "success")}.get(tag, ())
    facts = [f"{key.upper()}={plan.get(key,'')}" for key in dependency if plan.get(key)]
    if tag in ("CONTEXTO", "OBJETIVO") and causal.get("cause"):
        facts.append(f"CAUSA={causal['cause']}")
    if prior:
        facts.extend(f"ANTERIOR_{k}={v}" for k, v in prior.items())
    return (f"TASK=authored_mission_generation\nINSTRUCTION: Escreva somente {tag} em PT-BR; preserve fatos e entidades.\n"
        f"TEMA={req.theme}; TIPO={req.mission_type}; DIFICULDADE={req.difficulty}\n"
        + "\n".join(facts) + "\nRESPONSE:\n")


def parse_mission(raw: str) -> dict:
    # Existing strict schema validator: tags/order/completeness only.
    result = validate_generated_quest(raw)
    fields = result.get("fields", {}) if result.get("valid") else {}
    return fields


def quality_gate(fields: dict, expected: dict, plan: dict) -> list[str]:
    errors = []
    if tuple(fields) != TAGS: errors.append("fields_missing_or_order_invalid")
    for tag, value in (("TEMA", expected["theme"]), ("TIPO", expected["type"]),
                       ("DIFICULDADE", expected["difficulty"])):
        if fields.get(tag, "").strip().casefold() != value.strip().casefold(): errors.append(f"{tag.lower()}_mismatch")
    if any(not fields.get(k, "").strip() for k in TAGS): errors.append("empty_field")
    # Critical plan anchors must be verbalized; this lexical gate is conservative,
    # and does not claim to prove full semantic entailment.
    objective = fields.get("OBJETIVO", "").casefold()
    target_tokens = [w.casefold() for w in re.findall(r"[\wÀ-ÿ]+", plan.get("target", "")) if len(w) > 3]
    if target_tokens and not any(w in objective for w in target_tokens): errors.append("planned_target_absent")
    if len(fields.get("TITULO", "")) < 5: errors.append("title_too_short")
    prose = " ".join(fields.get(k, "") for k in ("TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA"))
    if "\ufffd" in prose: errors.append("invalid_utf8_replacement")
    if re.search(r"([A-ZÀ-Þ])\1{4,}", prose): errors.append("repeated_character_run")
    if len(re.findall(r"\b\w+\b", prose)) < 12: errors.append("insufficient_prose")
    if any(re.search(r"\b([\wÀ-ÿ]+)(?:\s+\1){1,}\b", fields.get(k, ""), re.I)
           for k in ("TITULO", "CONTEXTO", "OBJETIVO", "OBSTACULO", "RECOMPENSA")):
        errors.append("repeated_word")
    return sorted(set(errors))


def realize_one(model, tok, req: MissionRequest, symbolic: dict, strategy: str):
    plan = dict(symbolic["plan"])
    plan.update(symbolic["narrative_plan"])
    narrative = symbolic["narrative_plan"]
    causal = symbolic["causal_plan"]
    if strategy in {"integral", "integral_constrained"}:
        prompt = plan_prompt(req, plan, causal)
        raw, stats = sample(model, tok, prompt, req.seed or 0,
                            constrained=strategy == "integral_constrained")
        fields = parse_mission(raw)
        errors = quality_gate(fields, {"theme": req.theme, "type": req.mission_type,
            "difficulty": req.difficulty}, plan)
        if not stats.get("accepted_window"):
            errors.append(stats.get("error", "window_rejected"))
        errors.extend(validate_semantic_realization({"theme": req.theme, "mission_type": req.mission_type,
            "description": req.description, "universe": req.universe, "constraints": req.constraints},
            NarrativePlan(**symbolic["plan"]), narrative, fields))
        errors.extend(validate_combinatorial_realization(request={"theme": req.theme,
            "mission_type": req.mission_type, "difficulty": req.difficulty},
            plan=NarrativePlan(**symbolic["plan"]), narrative=narrative, fields=fields))
        if errors: return {"raw_neural": raw, "accepted": False, "errors": errors,
                           "stats": stats, "final_fields": symbolic["fields"], "source": "symbolic_fallback"}
        return {"raw_neural": raw, "accepted": True, "errors": [], "stats": stats,
                "final_fields": fields, "source": "transformer_v4a"}
    fields, raw_fields, stats_list, errors = {}, {}, [], []
    for i, tag in enumerate(TAGS):
        if tag in ("TEMA", "DIFICULDADE", "TIPO"):
            fields[tag] = {"TEMA": req.theme, "DIFICULDADE": req.difficulty, "TIPO": req.mission_type}[tag]
            continue
        raw, stat = sample(model, tok, field_prompt(tag, req, plan, causal, fields),
                           (req.seed or 0) + i, max_new_tokens=64)
        value = raw.split("[FIM]", 1)[0].strip().splitlines()[0].strip() if raw.strip() else ""
        fields[tag] = value
        raw_fields[tag] = raw
        stats_list.append(stat)
    # Add schema delimiters only for validation; field prose itself is model-produced.
    serialized = serialize_text(fields)
    parsed = parse_mission(serialized)
    errors = quality_gate(parsed, {"theme": req.theme, "type": req.mission_type,
        "difficulty": req.difficulty}, plan)
    errors.extend(stat.get("error", "window_rejected") for stat in stats_list if not stat.get("accepted_window"))
    errors.extend(validate_semantic_realization({"theme": req.theme, "mission_type": req.mission_type,
        "description": req.description, "universe": req.universe, "constraints": req.constraints},
        NarrativePlan(**symbolic["plan"]), narrative, parsed))
    errors.extend(validate_combinatorial_realization(request={"theme": req.theme,
        "mission_type": req.mission_type, "difficulty": req.difficulty},
        plan=NarrativePlan(**symbolic["plan"]), narrative=narrative, fields=parsed))
    if errors: return {"raw_neural": raw_fields, "accepted": False, "errors": errors,
        "stats": stats_list, "final_fields": symbolic["fields"], "source": "symbolic_fallback"}
    return {"raw_neural": raw_fields, "accepted": True, "errors": [], "stats": stats_list,
        "final_fields": parsed, "source": "transformer_v4a"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=8, help="pair seeds per checkpoint and strategy")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/etapa_30_neural_realizer")
    parser.add_argument("--checkpoint", choices=["pretraining", "instruction", "missions", "all"], default="all")
    args = parser.parse_args()
    if args.samples < 1: parser.error("--samples deve ser positivo")
    device = torch.device(args.device)
    if not PLANNER_CHECKPOINT.is_file(): raise FileNotFoundError(PLANNER_CHECKPOINT)
    neural_planner = load_planner(PLANNER_CHECKPOINT)
    tasks = []
    for i in range(args.samples):
        theme = THEMES[i % len(THEMES)]
        contexts = CONTEXTS_BY_THEME[theme]
        context = contexts[(i // len(THEMES)) % len(contexts)]
        mission_type = MISSION_TYPES[i % len(MISSION_TYPES)]
        difficulty = DIFFICULTIES[i % len(DIFFICULTIES)]
        tasks.append((theme, mission_type, difficulty, "", "", "", context["id"]))
    seeds = [4200 + i for i in range(args.samples)]
    selected = list(STAGES) if args.checkpoint == "all" else [args.checkpoint]
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    max_vram = 0
    for stage in selected:
        ckpt = STAGES[stage]
        if not ckpt.is_file(): raise FileNotFoundError(ckpt)
        ckpt_sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        model, tok, state = load_checkpoint(ckpt, device)
        if device.type == "cuda": torch.cuda.reset_peak_memory_stats(device)
        planner = QuestForgeHybrid(planner=neural_planner, composition_mode="combinatorial")
        official_planner = QuestForgeHybrid(planner=neural_planner, composition_mode="official")
        for i, row in enumerate(tasks[:args.samples]):
            theme, typ, difficulty, description, universe, constraints, context_id = row
            req = MissionRequest(theme, typ, difficulty, description, universe, constraints, seeds[i], context_id)
            try:
                symbolic = planner.generate(req, count=1)[0]
                official = official_planner.generate(req, count=1)[0]
            except RuntimeError as exc:
                records.append({"stage": stage, "seed": req.seed, "request": row,
                    "strategy": "planning_failed", "accepted": False,
                    "errors": ["symbolic_plan_rejected", str(exc)], "raw_neural": None,
                    "source": "none", "latency_seconds": 0.0, "tokens_total": 0})
                continue
            for strategy in ("integral", "integral_constrained", "fieldwise"):
                neural = realize_one(model, tok, req, symbolic, strategy)
                stat_values = neural["stats"] if isinstance(neural["stats"], list) else [neural["stats"]]
                records.append({"stage": stage, "checkpoint": str(ckpt.relative_to(ROOT)),
                    "checkpoint_sha256": ckpt_sha, "checkpoint_tokens_seen": state.get("tokens_seen"),
                    "seed": req.seed, "request": row[:6], "context_id": context_id, "strategy": strategy,
                    "official_fields": official["fields"], "official_text": official["text"],
                    "combinatorial_text": symbolic["text"],
                    "plan": symbolic["narrative_plan"], "causal_plan": symbolic["causal_plan"],
                    "symbolic_fields": symbolic["fields"], **neural,
                    "tokens_total": sum(s.get("prompt_tokens", 0) + s.get("generated_tokens", 0) for s in stat_values),
                    "model_token_positions": sum(s.get("processed_token_positions", 0) for s in stat_values),
                    "latency_seconds": sum(s.get("latency_seconds", 0.0) for s in stat_values),
                    "window_trim_steps": sum(s.get("window_trims", 0) for s in stat_values),
                    "structural_neural_valid": bool(strategy == "integral_constrained"
                        and validate_generated_quest(neural["raw_neural"])["valid"])})
                if stage == "missions" and i == 0 and strategy == "integral":
                    again = realize_one(model, tok, req, symbolic, strategy)
                    records[-1]["same_seed_reproducible"] = neural["raw_neural"] == again["raw_neural"]
        if device.type == "cuda":
            max_vram = max(max_vram, torch.cuda.max_memory_allocated(device))
        del model
        if device.type == "cuda": torch.cuda.empty_cache()
    output_path = args.output / "neural_realizer_raw.jsonl"
    output_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    summary = {"n": len(records), "records_per_stage_strategy": {}, "neural_accepted": 0,
        "symbolic_fallback": 0, "fallback_reasons": {}, "latency_median_seconds": None,
        "device": str(device), "peak_vram_bytes": max_vram,
        "peak_vram_note": "allocated PyTorch memory; 0 means execution on CPU",
        "peak_process_ram_bytes": None, "comparative_diversity": {}, "output": output_path.name}
    for r in records:
        key = f"{r['stage']}:{r['strategy']}"
        summary["records_per_stage_strategy"][key] = summary["records_per_stage_strategy"].get(key, 0) + 1
        if r.get("strategy") in {"integral", "integral_constrained", "fieldwise"}:
            summary["neural_accepted"] += int(r["accepted"])
            summary["symbolic_fallback"] += int(not r["accepted"])
        for reason in r["errors"]:
            summary["fallback_reasons"][reason] = summary["fallback_reasons"].get(reason, 0) + 1
    summary["latency_median_seconds"] = statistics.median([r["latency_seconds"] for r in records]) if records else 0
    summary["tokens_median_including_rejected_prompts"] = statistics.median([r["tokens_total"] for r in records]) if records else 0
    summary["model_token_positions_median"] = statistics.median([r.get("model_token_positions", 0) for r in records]) if records else 0
    for name, getter in (
        ("official_symbolic", lambda r: serialize_text(r["official_fields"])),
        ("combinatorial_symbolic", lambda r: r["combinatorial_text"]),
        ("transformer_integral_accepted", lambda r: serialize_text(r["final_fields"]) if r["strategy"] == "integral" and r["accepted"] else None),
        ("transformer_integral_constrained_accepted", lambda r: serialize_text(r["final_fields"]) if r["strategy"] == "integral_constrained" and r["accepted"] else None),
        ("transformer_fieldwise_accepted", lambda r: serialize_text(r["final_fields"]) if r["strategy"] == "fieldwise" and r["accepted"] else None),
    ):
        unique = {}
        for r in records:
            if r.get("strategy") in {"integral", "fieldwise"}:
                unique[(r.get("context_id"), r.get("seed"))] = getter(r)
        values = [v for v in unique.values() if v]
        summary["comparative_diversity"][name] = {"generated": len(values),
            "distinct_texts": len(set(values)), "exact_repeats": len(values)-len(set(values))}
    try:
        import psutil
        summary["peak_process_ram_bytes"] = psutil.Process().memory_info().rss
    except ImportError:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes
            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            counters = PMC(); counters.cb = ctypes.sizeof(PMC)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            if psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                summary["peak_process_ram_bytes"] = counters.PeakWorkingSetSize
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
