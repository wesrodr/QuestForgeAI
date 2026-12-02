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
from backend.hybrid.realization import serialize_text
from backend.hybrid.validation import validate_mission
from backend.product_scope import DIFFICULTIES, MISSION_TYPES, THEMES, select_official
from backend.hybrid.predefined_contexts import CONTEXTS_BY_THEME, context_for

DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "hybrid" / "narrative_planner_best_v2.pt"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Gera missões offline com planejamento neural e realização simbólica.")
    parser.add_argument("--interativo", action="store_true", help="pergunta os dados da missão no terminal")
    parser.add_argument("--tema")
    parser.add_argument("--tipo")
    parser.add_argument("--dificuldade")
    parser.add_argument("--contexto-id", help="identificador de um contexto oficial compatível com o tema")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--quantidade", type=int, default=1)
    parser.add_argument("--formato", choices=("texto", "json"), default="texto")
    parser.add_argument("--salvar", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args(argv)
    if not args.interativo and (not args.tema or not args.tipo):
        parser.error("--tema e --tipo são obrigatórios, exceto no modo --interativo")
    if not 1 <= args.quantidade <= 100:
        parser.error("--quantidade deve estar entre 1 e 100")
    if args.checkpoint.exists():
        planner = load_planner(args.checkpoint)
    else:
        parser.error(f"Checkpoint do planejador não encontrado: {args.checkpoint}. Restaure um checkpoint compatível ou indique outro caminho com --checkpoint.")
    engine = QuestForgeHybrid(planner)
    if args.interativo:
        print("QuestForgeAI — IA generativa neuro-simbólica especializada em missões de RPG")
        theme = args.tema or input("Tema: ").strip()
        mission_type = args.tipo or input(f"Tipo [{'/'.join(MISSION_TYPES)}]: ").strip()
        difficulty = args.dificuldade or input("Dificuldade [Fácil/Médio/Difícil; padrão Médio]: ").strip() or "Médio"
        selected_context_id = args.contexto_id
        if selected_context_id is None:
            options = CONTEXTS_BY_THEME.get(theme, ())
            print("Contexto da missão (0 = Contexto aleatório):")
            for index, option in enumerate(options, start=1):
                print(f"{index}. {option['label']}")
            choice = input("Opção [0]: ").strip() or "0"
            if choice != "0":
                try:
                    selected_context_id = options[int(choice) - 1]["id"]
                except (ValueError, IndexError):
                    parser.error("Seleção de contexto inválida.")
    else:
        theme, mission_type = args.tema, args.tipo
        difficulty = args.dificuldade or "Médio"
        selected_context_id = args.contexto_id
    try:
        theme = select_official(theme, THEMES, "Tema")
        mission_type = select_official(mission_type, MISSION_TYPES, "Tipo de missão")
        difficulty = select_official(difficulty, DIFFICULTIES, "Dificuldade")
        context_for(theme, selected_context_id)
    except ValueError as exc:
        parser.error(str(exc))
    request = MissionRequest(theme, mission_type, difficulty, seed=args.seed, context_id=selected_context_id)
    results = engine.generate(request, args.quantidade)
    for result in results:
        if result["context"]["unknown_terms"]:
            print("Aviso: interpretação semântica parcial para " + ", ".join(result["context"]["unknown_terms"]) + "; os rótulos foram preservados.", file=sys.stderr)
    output = "\n\n".join(x["text"] for x in results) if args.formato == "texto" else json.dumps(results, ensure_ascii=False, indent=2)
    print(output)
    if args.salvar:
        args.salvar.parent.mkdir(parents=True, exist_ok=True)
        args.salvar.write_text(output + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
