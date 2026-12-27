"""Local, machine-readable experiment records."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "experiments"


def put(path, data):
    temp = path.with_suffix(".part")
    temp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    temp.replace(path)


def get(path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_text())


def append(path, data):
    with path.open("a") as f:
        f.write(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
