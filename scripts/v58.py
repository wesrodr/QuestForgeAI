"""Compact DVC entry point for V5.8 data generation, preparation, and audit."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

mode = sys.argv[1] if len(sys.argv) > 1 else ""
if mode == "audit":
    sys.argv = [sys.argv[0]]
    from scripts.audit_combinatorial_supervision import main
else:
    from scripts.prepare_combinatorial_supervision import main
main()
