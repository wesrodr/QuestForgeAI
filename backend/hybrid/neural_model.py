"""Planejador neural multi-classe pequeno, treinado apenas com missões train."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
from torch import nn

from backend.hybrid.context_interpreter import interpret
from backend.hybrid.knowledge_base import TRAINING_FEATURE_LEXICON

INTENT_LABELS = ["investigar", "localizar", "recuperar", "proteger", "transportar", "reparar", "negociar", "impedir", "explorar", "criar"]
THEMES = ["fantasia", "ficção científica", "medieval", "futurista", "contemporâneo"]
TYPES = ["exploração", "combate", "investigação", "sobrevivência", "diplomacia e intriga social"]
DIFFICULTIES = ["fácil", "média", "difícil"]
FEATURES = ["tecnologia", "urbano", "historico", "sobrenatural", "isolamento", "conflito_social", "risco_ambiental"]
INPUT_SIZE = len(THEMES) + len(TYPES) + len(DIFFICULTIES) + len(FEATURES)

VERB_MAP = {
    "investigar": "investigar", "descobrir": "investigar", "identificar": "investigar", "determinar": "investigar", "verificar": "investigar", "comparar": "investigar", "rastrear": "investigar", "reconstruir": "investigar", "registrar": "investigar", "coletar": "investigar", "examinar": "investigar", "analisar": "investigar", "confirmar": "investigar",
    "encontrar": "localizar", "localizar": "localizar", "achar": "localizar", "buscar": "localizar",
    "recuperar": "recuperar", "resgatar": "recuperar", "retirar": "recuperar", "recolher": "recuperar", "salvar": "recuperar",
    "proteger": "proteger", "defender": "proteger", "guardar": "proteger", "isolar": "proteger",
    "levar": "transportar", "conduzir": "transportar", "escoltar": "transportar", "transferir": "transportar", "transportar": "transportar",
    "restaurar": "reparar", "reparar": "reparar", "consertar": "reparar", "reativar": "reparar",
    "negociar": "negociar", "acordar": "negociar", "convencer": "negociar", "definir": "negociar",
    "impedir": "impedir", "evitar": "impedir", "interromper": "impedir", "derrotar": "impedir", "vencer": "impedir",
    "mapear": "explorar", "alcançar": "explorar", "seguir": "explorar", "explorar": "explorar", "rastreá-lo": "investigar",
    "criar": "criar", "estabelecer": "criar", "organizar": "criar", "montar": "criar", "planejar": "criar",
}


def encode_request(theme: str, mission_type: str, difficulty: str, description: str = "", universe: str = "", constraints: str = "", feature_lexicon=None, context_features: tuple[str, ...] = ()) -> torch.Tensor:
    # Inference retains the frozen feature vocabulary and input layout used by
    # the official checkpoint. UI label "Médio" maps to training label "Média".
    ctx = interpret(theme, mission_type, description, universe, constraints,
                    feature_lexicon=feature_lexicon or TRAINING_FEATURE_LEXICON)
    difficulty_value = "média" if difficulty.casefold() == "médio" else difficulty.casefold()
    values = [theme.casefold(), mission_type.casefold(), difficulty_value]
    vector = [float(values[0] == x) for x in THEMES]
    vector += [float(values[1] == x) for x in TYPES]
    vector += [float(values[2] == x) for x in DIFFICULTIES]
    feature_set = set(ctx["features"]) | set(context_features)
    vector += [float(x in feature_set) for x in FEATURES]
    # Tipos/temas livres continuam representados semanticamente em vez de rejeitados.
    vector[5 + len(TYPES) + len(DIFFICULTIES):] = [float(x in feature_set) for x in FEATURES]
    return torch.tensor(vector, dtype=torch.float32)


class NarrativePlanner(nn.Module):
    def __init__(self, input_size: int = INPUT_SIZE, hidden_size: int = 48, output_size: int = len(INTENT_LABELS)):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(input_size, hidden_size), nn.Tanh(), nn.Linear(hidden_size, hidden_size), nn.Tanh(), nn.Linear(hidden_size, output_size))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features)


def intent_groups_for_type(mission_type: str) -> list[list[str]]:
    import unicodedata
    explicit = unicodedata.normalize("NFD", mission_type.casefold())
    explicit = "".join(ch for ch in explicit if unicodedata.category(ch) != "Mn")
    groups = (
        ("investiga", ["investigar", "localizar"]), ("mister", ["investigar"]),
        ("explora", ["explorar", "localizar"]), ("cartograf", ["explorar"]), ("mape", ["explorar"]),
        ("combate", ["impedir", "proteger"]),
        ("sobreviv", ["proteger", "transportar", "recuperar"]),
        ("diplom", ["negociar", "criar"]), ("resgat", ["localizar", "recuperar", "transportar"]),
        ("intriga", ["investigar", "negociar", "criar"]),
        ("escolta", ["transportar", "proteger"]), ("sabot", ["impedir"]),
        ("organiz", ["criar"]), ("analise tatica", ["investigar"]),
        ("negocia", ["negociar", "criar"]), ("fuga", ["transportar", "proteger"]),
        ("defesa", ["proteger", "impedir"]), ("defender", ["proteger", "impedir"]),
        ("coleta", ["recuperar", "localizar"]), ("reparo", ["reparar"]),
        ("reparar", ["reparar"]), ("criacao", ["criar", "negociar"]),
        ("evacua", ["transportar", "proteger"]), ("escape", ["transportar", "proteger"]),
        ("infiltra", ["localizar", "investigar"]), ("rastrea", ["investigar", "localizar"]),
        ("conten", ["proteger", "impedir"]), ("media", ["negociar", "criar"]),
        ("busca", ["localizar", "investigar"]), ("salvamento", ["localizar", "recuperar", "transportar"]),
        ("espionagem", ["investigar", "localizar", "impedir"]), ("reconstr", ["reparar", "investigar"]),
        ("composta", ["investigar", "recuperar", "proteger", "transportar", "negociar", "impedir"]),
        ("prote", ["proteger", "impedir"]),
    )
    matched = [values for key, values in groups if key in explicit]
    return matched or [INTENT_LABELS]


def allowed_intents_for_type(mission_type: str) -> list[str]:
    return list(dict.fromkeys(intent for group in intent_groups_for_type(mission_type) for intent in group))


def infer_intent(model: NarrativePlanner, theme: str, mission_type: str, difficulty: str, description: str = "", universe: str = "", constraints: str = "", generator: torch.Generator | random.Random | None = None, use_neural: bool = True, context_features: tuple[str, ...] = (), temperature: float = 1.35, top_k: int = 3, avoid_intent: str | None = None, allowed_intents_override: list[str] | None = None) -> tuple[str, list[float]]:
    typed_allowed = allowed_intents_for_type(mission_type)
    allowed = [intent for intent in typed_allowed if intent in allowed_intents_override] if allowed_intents_override is not None else typed_allowed
    if not allowed:
        raise ValueError("Nenhuma intenção neural permitida para o tipo e contexto solicitados.")
    if avoid_intent and len(allowed) > 1 and avoid_intent in allowed:
        allowed = [intent for intent in allowed if intent != avoid_intent]
    if not use_neural:
        choices = allowed
        if isinstance(generator, random.Random):
            return generator.choice(choices), []
        index = int(torch.randint(len(choices), (1,), generator=generator).item())
        return choices[index], []
    if temperature <= 0 or top_k < 1:
        raise ValueError("temperature deve ser positiva e top_k deve ser maior que zero.")
    with torch.inference_mode():
        logits = model(encode_request(theme, mission_type, difficulty, description, universe, constraints, context_features=context_features))
        mask = torch.tensor([label not in allowed for label in INTENT_LABELS], dtype=torch.bool, device=logits.device)
        probs = torch.softmax(logits.masked_fill(mask, float("-inf")), dim=-1)
    candidates = torch.where(probs > 0)[0].tolist()
    candidates.sort(key=lambda index: float(probs[index]), reverse=True)
    candidates = candidates[:min(top_k, len(candidates))]
    weights = [float(probs[index]) ** (1.0 / temperature) for index in candidates]
    if isinstance(generator, random.Random):
        idx = generator.choices(candidates, weights=weights, k=1)[0]
    else:
        sampling_weights = probs.new_zeros(probs.shape)
        sampling_weights[candidates] = probs.new_tensor(weights)
        idx = int(torch.multinomial(sampling_weights, 1, generator=generator).item())
    return INTENT_LABELS[idx], probs.tolist()


def _target(objective: str) -> str:
    words = objective.casefold().split()
    verb = words[0].strip(".,;:!") if words else ""
    return VERB_MAP.get(verb, "investigar")


def _record_fields(block: str) -> dict[str, str]:
    result = {}
    for line in block.splitlines():
        if line.startswith("[") and "] " in line:
            key, value = line[1:].split("] ", 1)
            result[key] = value
    return result


def _features(fields: dict[str, str]) -> torch.Tensor:
    # Não incluir OBJETIVO/OBSTACULO na entrada: o rótulo vem do objetivo e isso vazaria a resposta.
    return encode_request(fields.get("TEMA", ""), fields.get("TIPO", ""), fields.get("DIFICULDADE", ""), fields.get("CONTEXTO", ""), feature_lexicon=TRAINING_FEATURE_LEXICON)


def train_planner(dataset_path: Path, manifest_path: Path, checkpoint_path: Path, metrics_path: Path, seed: int = 20261128, epochs: int = 240) -> dict:
    random.seed(seed); torch.manual_seed(seed)
    quests = [x.strip() for x in dataset_path.read_text(encoding="utf-8").split("\n\n") if x.strip()]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    train_rows = [r for r in manifest["records"] if r["split"] == "train"]
    val_rows = [r for r in manifest["records"] if r["split"] == "validation"]
    assert len(train_rows) == 400 and len(val_rows) == 50
    examples = []
    for r in train_rows:
        fields = _record_fields(quests[r["index"]]); obj = fields.get("OBJETIVO", "")
        examples.append((_features(fields), INTENT_LABELS.index(_target(obj))))
    val = [(_features(_record_fields(quests[r["index"]])), INTENT_LABELS.index(_target(_record_fields(quests[r["index"]]).get("OBJETIVO", "")))) for r in val_rows]
    x = torch.stack([a for a, _ in examples]); y = torch.tensor([b for _, b in examples])
    vx = torch.stack([a for a, _ in val]); vy = torch.tensor([b for _, b in val])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    training_started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = NarrativePlanner().to(device); x=x.to(device); y=y.to(device); vx=vx.to(device); vy=vy.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=0.01)
    history = []; best_validation = float("inf"); best_state = None; best_epoch = 0
    for epoch in range(epochs):
        model.train(); opt.zero_grad(set_to_none=True); logits = model(x); loss = nn.functional.cross_entropy(logits, y); loss.backward(); opt.step()
        model.eval()
        with torch.inference_mode():
            vl = nn.functional.cross_entropy(model(vx), vy).item()
            acc = (model(vx).argmax(-1) == vy).float().mean().item()
        history.append({"epoch": epoch + 1, "train_loss": float(loss.item()), "validation_loss": vl, "validation_accuracy": acc})
        if vl < best_validation:
            best_validation = vl; best_epoch = epoch + 1
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    elapsed_seconds = time.perf_counter() - training_started
    cuda_peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    model.load_state_dict(best_state)
    model.eval()
    with torch.inference_mode():
        best_train_accuracy = float((model(x).argmax(-1) == y).float().mean().item())
        best_validation_accuracy = float((model(vx).argmax(-1) == vy).float().mean().item())
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True); metrics_path.parent.mkdir(parents=True, exist_ok=True)
    state = {"schema_version": 1, "model_state": best_state, "seed": seed, "best_epoch": best_epoch, "labels": INTENT_LABELS, "input_size": INPUT_SIZE, "hidden_size": 48, "train_count": len(examples), "validation_count": len(val), "training_feature_lexicon": {key: sorted(values) for key, values in TRAINING_FEATURE_LEXICON.items()}, "input_policy": "theme/type/difficulty/context only; objective and obstacle excluded to prevent target leakage", "data_source": "dataset/quests.txt via dataset/splits_manifest.json; train/validation only"}
    torch.save(state, checkpoint_path)
    metrics = {"seed": seed, "epochs": epochs, "best_epoch": best_epoch, "device": str(device), "parameters": sum(p.numel() for p in model.parameters()), "train_count": len(examples), "validation_count": len(val), "input_policy": "theme/type/difficulty/context only; objective and obstacle excluded to prevent target leakage", "best_train_accuracy": best_train_accuracy, "validation_accuracy": best_validation_accuracy, "initial_train_loss": history[0]["train_loss"], "final_train_loss": history[-1]["train_loss"], "final_validation_loss": history[-1]["validation_loss"], "best_validation_loss": best_validation, "elapsed_seconds": elapsed_seconds, "cuda_peak_bytes": cuda_peak_bytes, "history": history}
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metrics


def load_planner(path: Path) -> NarrativePlanner:
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = NarrativePlanner(input_size=state["input_size"], hidden_size=state["hidden_size"], output_size=len(state["labels"]))
    model.load_state_dict(state["model_state"]); model.eval()
    return model
