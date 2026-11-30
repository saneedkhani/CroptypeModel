"""Print the PyTorch wheel tag for this machine: cu128 / cu126 / cu124 / cu121 / cu118 from the CUDA version the NVIDIA
driver supports (`nvidia-smi`), or cpu when there is no NVIDIA driver. Used by setup_env.sh / setup_env.ps1.

    python setup/torch_index.py            -> e.g. cu126
"""
import re
import shutil
import subprocess

TAGS = [("cu128", (12, 8)), ("cu126", (12, 6)), ("cu124", (12, 4)), ("cu121", (12, 1)), ("cu118", (11, 8))]


def main() -> str:
    if not shutil.which("nvidia-smi"):
        return "cpu"
    try:
        out = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return "cpu"
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", out)
    if not m:
        return "cpu"
    v = (int(m.group(1)), int(m.group(2)))
    for tag, need in TAGS:
        if v >= need:
            return tag
    return "cpu"


if __name__ == "__main__":
    print(main())
