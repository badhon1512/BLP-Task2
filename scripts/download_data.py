"""Clone or update the official BLP-2027 Task 2 repository and verify the data splits.

uv run python scripts/download_data.py              # sync repo + verify data
uv run python scripts/download_data.py --encoders   # also cache the BERTScore encoders
"""

import argparse
import os
import subprocess
import sys
from collections import Counter

from blp27.data import DATA_DIR, LANGS, OFFICIAL_DIR, load_split

REPO_URL = "https://github.com/AridHasan/blp27_task2.git"

EXPECTED_COUNTS = {
    "train": {"bn": 13909, "en": 12973, "as": 1131, "hi": 9288},
    "dev": {"bn": 1883, "en": 1820, "as": 157, "hi": 1286},
    "dev_test": {"bn": 3667, "en": 3435, "as": 545, "hi": 2745},
}

SCORER_ENCODERS = ("csebuetnlp/banglabert", "bert-base-uncased", "ai4bharat/IndicBERTv2-MLM-only")


def sync_repo() -> None:
    if (OFFICIAL_DIR / ".git").exists():
        cmd = ["git", "-C", str(OFFICIAL_DIR), "pull", "--ff-only"]
    else:
        cmd = ["git", "clone", "--depth", "1", REPO_URL, str(OFFICIAL_DIR)]
    subprocess.run(cmd, check=True)


def verify_splits() -> bool:
    ok = True
    for split, expected in EXPECTED_COUNTS.items():
        counts = Counter(row["lang"] for row in load_split(split))
        status = "ok" if counts == Counter(expected) else "MISMATCH"
        ok &= status == "ok"
        print(f"{split:<9} {status:<9} " + "  ".join(f"{lang}={counts[lang]}" for lang in LANGS))

    test_path = DATA_DIR / "test" / "all.jsonl"
    if test_path.exists():
        counts = Counter(row["lang"] for row in load_split("test"))
        print(f"{'test':<9} {'found':<9} " + "  ".join(f"{lang}={counts[lang]}" for lang in LANGS))
    else:
        print(f"{'test':<9} not yet released (expected Jan 15, 2027)")
    return ok


def cache_encoders() -> None:
    # Xet downloads 404 on legacy repo aliases such as bert-base-uncased.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from transformers import AutoModel, AutoTokenizer

    for model_id in SCORER_ENCODERS:
        print(f"Caching {model_id}")
        AutoTokenizer.from_pretrained(model_id)
        AutoModel.from_pretrained(model_id)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--encoders", action="store_true", help="Download the official scorer encoders.")
    parser.add_argument("--skip-sync", action="store_true", help="Verify the local copy without pulling.")
    args = parser.parse_args()

    if not args.skip_sync:
        sync_repo()
    if not verify_splits():
        sys.exit("Split sizes differ from the official numbers.")
    if args.encoders:
        cache_encoders()


if __name__ == "__main__":
    main()
