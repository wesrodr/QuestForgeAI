"""Verify every file recorded in the sibling V4 backup manifest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKUP = ROOT.parent / "QuestForgeAI_Backup_V4"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    if ROOT.name != "QuestForgeAI" or not BACKUP.is_dir():
        raise SystemExit(f"Expected sibling backup not found: {BACKUP}")
    manifest = json.loads((BACKUP / "manifest.sha256.json").read_text(encoding="utf-8-sig"))
    groups = ("datasets", "checkpoints", "artifact_checkpoints", "legacy_code")
    entries = [row for group in groups for row in manifest.get(group, [])]
    if len(entries) != manifest.get("file_count"):
        raise SystemExit("Manifest file_count does not match its entries")
    failures = []
    for row in entries:
        path = BACKUP / row["archive"]
        if not path.is_file() or path.stat().st_size != row["size_bytes"] or sha256(path) != row["sha256"]:
            failures.append(row["archive"])
    report = {"backup": str(BACKUP), "files_checked": len(entries),
              "bytes": sum(row["size_bytes"] for row in entries),
              "verified": not failures, "failures": failures[:10]}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
