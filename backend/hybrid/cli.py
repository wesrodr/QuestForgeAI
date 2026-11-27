"""CLI offline do gerador QuestForge neuro-simbólico."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.hybrid.generator import MissionRequest, QuestForgeHybrid
from backend.hybrid.neural_model import load_planner

DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "hybrid" / "narrative_planner_best_v2.pt"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Gera missões offline com planejamento neural e realização simbólica.")
    parser.add_argument("--tema", required=True)
    parser.add_argument("--tipo", required=True)
    parser.add_argument("--dificuldade", default="Média")
    parser.add_argument("--descricao", default="")
    parser.add_argument("--universo", default="")
    parser.add_argument("--restricoes", default="")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--quantidade", type=int, default=1)
    parser.add_argument("--formato", choices=("texto", "json"), default="texto")
    parser.add_argument("--salvar", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args(argv)
    if not 1 <= args.quantidade <= 100:
        parser.error("--quantidade deve estar entre 1 e 100")
    if args.checkpoint.exists():
        planner = load_planner(args.checkpoint)
    else:
        parser.error(f"Checkpoint do planejador não encontrado: {args.checkpoint}. Execute backend.hybrid.run_experiment primeiro.")
    engine = QuestForgeHybrid(planner)
    request = MissionRequest(args.tema, args.tipo, args.dificuldade, args.descricao, args.universo, args.restricoes, args.seed)
    results = engine.generate(request, args.quantidade)
    for result in results:
        if result["context"]["unknown_terms"]:
            print("Aviso: interpretação semântica parcial para " + ", ".join(result["context"]["unknown_terms"]) + "; os rótulos foram preservados e os demais dados fornecidos orientaram a missão.", file=sys.stderr)
    output = "\n\n".join(x["text"] for x in results) if args.formato == "texto" else json.dumps(results, ensure_ascii=False, indent=2)
    print(output)
    if args.salvar:
        args.salvar.parent.mkdir(parents=True, exist_ok=True)
        args.salvar.write_text(output + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
