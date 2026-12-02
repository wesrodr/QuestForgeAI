"""Isolated DVC add/push/pull/hash test against the configured local remote."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import subprocess
import tempfile
import uuid
from pathlib import Path

import yaml


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def run(command: list[str], cwd: Path) -> str:
    result = subprocess.run(command, cwd=cwd, check=True, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env={**os.environ, "PYTHONUTF8": "1",
                                 "DVC_SITE_CACHE_DIR": str(cwd / ".dvc" / "site-cache")})
    return result.stdout.strip()


def remove_readonly(function, path, _exc_info) -> None:
    os.chmod(path, stat.S_IWRITE)
    function(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dvc", type=Path, default=Path(".venv-dvc/Scripts/dvc.exe"))
    parser.add_argument("--remote", type=Path, default=Path("../QuestForgeAI_DVC_Remote"))
    args = parser.parse_args()
    dvc = args.dvc.resolve()
    remote = args.remote.resolve()
    project = Path(__file__).resolve().parents[1]
    if not dvc.is_file() or not remote.is_dir():
        raise SystemExit("DVC executable or configured remote directory is missing")
    if remote == project or project in remote.parents:
        raise SystemExit("The smoke remote must remain outside the repository")

    payload = "QuestForgeAI isolated DVC round-trip; no dataset content.\n"
    expected_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    test_remote = remote / f".dvc-smoke-{uuid.uuid4().hex}"
    test_remote.mkdir()
    try:
        with tempfile.TemporaryDirectory(prefix="questforge-dvc-smoke-") as temp:
            root = Path(temp)
            repo = root / "repo"
            repo.mkdir()
            run(["git", "init", "-q"], repo)
            run([str(dvc), "init", "--quiet"], repo)
            run([str(dvc), "remote", "add", "--default", "smoke_local", str(test_remote)], repo)
            data = repo / "smoke_payload.txt"
            data.write_text(payload, encoding="utf-8", newline="")
            run([str(dvc), "add", "smoke_payload.txt"], repo)
            metadata = yaml.safe_load((repo / "smoke_payload.txt.dvc").read_text(encoding="utf-8"))
            dvc_hash = metadata["outs"][0]["md5"]
            cache_file = repo / ".dvc" / "cache" / "files" / "md5" / dvc_hash[:2] / dvc_hash[2:]
            remote_file = test_remote / "files" / "md5" / dvc_hash[:2] / dvc_hash[2:]
            push_output = run([str(dvc), "push"], repo)
            if not remote_file.is_file():
                raise RuntimeError(f"DVC push did not create expected remote object: {remote_file}")
            data.unlink()
            if cache_file.exists():
                cache_file.chmod(stat.S_IWRITE)
                cache_file.unlink()
            pull_output = run([str(dvc), "pull"], repo)
            if not data.is_file() or sha256(data) != expected_hash:
                raise RuntimeError("DVC pull did not restore the exact smoke payload")
            if hashlib.md5(data.read_bytes()).hexdigest() != dvc_hash:
                raise RuntimeError("Restored file's DVC MD5 differs from its metadata")

            if hashlib.md5(remote_file.read_bytes()).hexdigest() != dvc_hash:
                raise RuntimeError("Remote test object hash mismatch; refusing cleanup")
            print(json.dumps({"dvc_version": run([str(dvc), "--version"], project).splitlines()[0],
                              "operation": "isolated add/push/delete-local-cache/pull",
                              "sha256": expected_hash, "dvc_md5": dvc_hash,
                              "push_succeeded": bool(push_output), "pull_succeeded": bool(pull_output),
                              "workspace_file_restored": True, "temporary_remote_cleaned": True,
                              "test_repository": "temporary and removed"}, ensure_ascii=False, indent=2))
    finally:
        shutil.rmtree(test_remote, onexc=remove_readonly)


if __name__ == "__main__":
    main()
