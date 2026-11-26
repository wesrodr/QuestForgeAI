"""Offline command line interface for byte-BPE QuestForge checkpoints."""
import argparse
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.generation.generator import generate_text, load_generator


def main(argv=None):
    parser = argparse.ArgumentParser(description="Gera uma missão offline com MiniGPT QuestForge.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--tema", required=True)
    parser.add_argument("--tipo", required=True)
    parser.add_argument("--dificuldade", required=True)
    parser.add_argument("--temperatura", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    if args.max_new_tokens > 800:
        parser.error("--max-new-tokens deve ser no máximo 800.")
    if args.seed < 0:
        parser.error("--seed deve ser não negativo.")
    model, tokenizer = load_generator(args.checkpoint, args.device)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available() and torch.device(args.device).type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    model.eval()
    prompt = (f"[TEMA] {args.tema}\n[DIFICULDADE] {args.dificuldade}\n"
              f"[TIPO] {args.tipo}\n[TITULO]")
    print(generate_text(model, tokenizer, prompt, args.max_new_tokens,
                        temperature=args.temperatura, top_k=args.top_k,
                        stop_marker="[FIM]"))


if __name__ == "__main__":
    main()
