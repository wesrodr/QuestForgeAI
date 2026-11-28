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

DEFAULT_CHECKPOINT = ROOT / "checkpoints" / "hybrid" / "narrative_planner_best_v2.pt"
GENERATED_TYPE_BY_INTENT = {
    "investigar": "Investigação",
    "localizar": "Busca",
    "recuperar": "Resgate",
    "proteger": "Proteção",
    "transportar": "Escolta",
    "reparar": "Reparo",
    "negociar": "Diplomacia",
    "impedir": "Contenção",
    "explorar": "Exploração",
    "criar": "Construção",
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Gera missões offline com planejamento neural e realização simbólica.")
    parser.add_argument("--interativo", action="store_true", help="pergunta os dados da missão no terminal")
    parser.add_argument("--tema")
    parser.add_argument("--tipo")
    parser.add_argument("--dificuldade")
    parser.add_argument("--descricao", default="")
    parser.add_argument("--universo", default="")
    parser.add_argument("--restricoes", default="")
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
        parser.error(f"Checkpoint do planejador não encontrado: {args.checkpoint}. Execute backend.hybrid.run_experiment primeiro.")
    engine = QuestForgeHybrid(planner)
    if args.interativo:
        print("QuestForgeAI — gerador neuro-simbólico (checkpoint v2)")
        theme = args.tema or input("Tema: ").strip()
        while not theme:
            theme = input("Tema não pode ficar vazio. Tema: ").strip()
        difficulty = args.dificuldade or input("Dificuldade [Fácil/Média/Difícil; padrão Média]: ").strip() or "Média"
        # A categoria ampla libera o planejador para escolher a intenção; o rótulo
        # final do tipo é derivado da intenção escolhida para cada missão.
        request = MissionRequest(theme, "Investigação, exploração, combate, sobrevivência, diplomacia, resgate, reparo, sabotagem, construção", difficulty, args.descricao, args.universo, args.restricoes, args.seed)
    else:
        request = MissionRequest(args.tema, args.tipo, args.dificuldade or "Média", args.descricao, args.universo, args.restricoes, args.seed)
    results = engine.generate(request, args.quantidade)
    if args.interativo:
        for result in results:
            result["fields"]["TIPO"] = GENERATED_TYPE_BY_INTENT[result["plan"]["intent"]]
            result["text"] = serialize_text(result["fields"])
            result["validation"] = validate_mission(result["text"], requested_theme=request.theme)
            if not result["validation"]["valid"]:
                raise RuntimeError(f"Missão gerada reprovada na validação: {result['validation']['errors']}")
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
