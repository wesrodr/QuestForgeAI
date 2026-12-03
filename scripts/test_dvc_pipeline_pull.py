"""Pull the real V5 DVC pipeline into an isolated repository/cache and verify SHA-256."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TRACKED_DIRS = ("dataset/bronze", "dataset/silver/processed", "dataset/silver/samples",
                "dataset/gold/processed", "artifacts/v5/tokenizer", "artifacts/v5/lm_data",
                "artifacts/v5/pretraining", "artifacts/v5/evaluation",
                "artifacts/v5/narrative_data", "artifacts/v5/narrative_specialization",
                "artifacts/v5/narrative_evaluation", "artifacts/v5/mission_finetuning",
                "artifacts/v5/mission_evaluation")
TRACKED_FILES = ("dataset/bronze.dvc", "dvc.yaml", "dvc.lock", "params.yaml",
                 "reports/v52_silver_audit.json", "reports/v53_gold_leakage.json",
                 "reports/v56_dataset2_audit.json",
                 "reports/v5_transformer_smoke.json", "reports/v5_precision_benchmark.json",
                 "reports/v5_precision_benchmark.json.dvc", "artifacts/v5/mission_finetuning.dvc",
                 "artifacts/v5/mission_evaluation.dvc")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run(command: list[str], cwd: Path) -> str:
    env = {**os.environ, "PYTHONUTF8": "1",
           "DVC_SITE_CACHE_DIR": str(cwd / ".dvc" / "site-cache"),
           "DVC_NO_ANALYTICS": "true"}
    result = subprocess.run(command, cwd=cwd, check=True, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    return result.stdout.strip()


def remove_readonly(function, path, _exc_info) -> None:
    os.chmod(path, stat.S_IWRITE)
    function(path)


def inventory(source: Path) -> dict[str, str]:
    files = {}
    for directory in TRACKED_DIRS:
        base = source / directory
        if base.is_dir():
            for path in base.rglob("*"):
                if path.is_file() and path.name != ".gitignore":
                    files[path.relative_to(source).as_posix()] = sha256(path)
    for rel in TRACKED_FILES[4:]:
        path = source / rel
        if path.is_file():
            files[rel] = sha256(path)
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dvc", type=Path, default=ROOT / ".venv-dvc/Scripts/dvc.exe")
    parser.add_argument("--remote", type=Path, default=ROOT.parent / "QuestForgeAI_DVC_Remote")
    args = parser.parse_args()
    dvc, remote = args.dvc.resolve(), args.remote.resolve()
    if not dvc.is_file() or not remote.is_dir():
        raise SystemExit("DVC executable or local remote is missing")
    expected = inventory(ROOT)
    if not expected or not (ROOT / "dvc.lock").is_file():
        raise SystemExit("Run the real DVC pipeline and push its outputs before this isolated pull test")
    temp_root = Path(tempfile.mkdtemp(prefix="questforge-v5-pull-"))
    repo = temp_root / "repo"
    repo.mkdir()
    try:
        run(["git", "init", "-q"], repo)
        run([str(dvc), "init", "--no-scm", "--quiet"], repo)
        run([str(dvc), "remote", "add", "--default", "v5_local", str(remote)], repo)
        for rel in TRACKED_FILES:
            source, target = ROOT / rel, repo / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        pull_output = run([str(dvc), "pull"], repo)
        actual = inventory(repo)
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        mismatches = sorted(k for k in set(expected) & set(actual) if expected[k] != actual[k])
        if missing or extra or mismatches:
            raise RuntimeError(json.dumps({"missing": missing[:20], "extra": extra[:20],
                                           "sha256_mismatch": {k: {"expected": expected[k], "actual": actual[k]}
                                                               for k in mismatches[:20]}}, ensure_ascii=False))
        print(json.dumps({"dvc": run([str(dvc), "--version"], ROOT), "operation": "isolated_pipeline_pull",
                          "independent_cache": str(repo / ".dvc/cache"), "files_verified": len(expected),
                          "sha256_mismatches": 0, "dvc_pull_succeeded": True,
                          "pull_output": pull_output[-2000:], "temporary_repo_removed": True},
                         ensure_ascii=False, indent=2))
    finally:
        shutil.rmtree(temp_root, onexc=remove_readonly)


if __name__ == "__main__":
    main()
