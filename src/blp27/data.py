import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OFFICIAL_DIR = ROOT / "official"
DATA_DIR = OFFICIAL_DIR / "data"

LANGS = ("bn", "en", "as", "hi")
SPLITS = ("train", "dev", "dev_test", "test")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def split_path(split: str) -> Path:
    if split not in SPLITS:
        raise ValueError(f"Unknown split '{split}', expected one of {SPLITS}")
    return DATA_DIR / split / "all.jsonl"


def load_split(split: str, langs: tuple[str, ...] = LANGS) -> list[dict]:
    path = split_path(split)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: uv run python scripts/download_data.py")
    return [row for row in read_jsonl(path) if row["lang"] in langs]
