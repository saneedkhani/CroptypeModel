"""Pre-commit check (AGENTS.md "Git safety"): stop a commit that would add
  * a file larger than the limit (default 50 MB; GitHub refuses files > 100 MB),
  * data / model / database / archive files that must stay local (.pt .npy .npz .parquet .db .zip .tif ...),
  * secrets (.env, kaggle.json, access_token, Kaggle API tokens, private keys),
  * a Git LFS rule (Git LFS is not used in this repository).

    python setup/check_staged_sizes.py              check the staged files (git add ... first)
    python setup/check_staged_sizes.py --max-mb 20

Optional Git hook (runs it before every commit):
    cp setup/pre-commit .git/hooks/pre-commit       (Linux / WSL / Git Bash; then: chmod +x .git/hooks/pre-commit)
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import PurePosixPath

LOCAL_ONLY = {".pt", ".pth", ".npy", ".npz", ".parquet", ".db", ".zip", ".tif", ".tiff", ".joblib", ".onnx", ".pdf"}
SECRET_NAMES = {".env", "kaggle.json", "access_token"}
SECRET_PATTERNS = [re.compile(rb"KGAT_[A-Za-z0-9]{16,}"), re.compile(rb"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
                   re.compile(rb"\"key\"\s*:\s*\"[0-9a-f]{32}\"")]


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-mb", type=float, default=50.0)
    a = ap.parse_args()
    files = [f for f in git("diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z").decode().split("\0") if f]
    problems = []
    for f in files:
        p = PurePosixPath(f)
        size = int(git("cat-file", "-s", f":{f}").decode().strip())
        if size > a.max_mb * 1024 * 1024:
            problems.append(f"{f}: {size / 1024 ** 2:.1f} MB > {a.max_mb} MB")
        if p.suffix.lower() in LOCAL_ONLY:
            problems.append(f"{f}: {p.suffix} files stay local (see .gitignore)")
        if p.name in SECRET_NAMES or (p.name.startswith(".env") and p.name != ".env.example"):
            problems.append(f"{f}: secrets must never be committed")
        if size < 2 * 1024 * 1024:
            blob = git("show", f":{f}")
            if any(rx.search(blob) for rx in SECRET_PATTERNS):
                problems.append(f"{f}: looks like it contains a credential / API token")
            if p.name == ".gitattributes" and b"filter=lfs" in blob:
                problems.append(f"{f}: Git LFS rules are not allowed in this repository")
    for x in problems:
        print("BLOCKED:", x)
    print(f"checked {len(files)} staged files: {'OK' if not problems else f'{len(problems)} problem(s)'}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
