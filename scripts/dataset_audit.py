"""Read-only unless --build is specified. Never overwrite archived v2 evidence."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from src.data.seed_dataset import build_cache
from src.data.seed_protocol import audit, CACHE_NAME, raw_index, fingerprint


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default=os.getenv("DATA_ROOT", "/root/autodl-tmp"))
    p.add_argument("--cache", default=os.getenv("SEED_CACHE"))
    p.add_argument("--out", type=Path, default=Path("results/_audit/seed_v3.json"))
    p.add_argument("--build", action="store_true")
    p.add_argument("--headers-only", action="store_true")
    args = p.parse_args()
    root = Path(args.data_root) / "SEED"
    raw = Path(os.getenv("SEED_EEG_DIR", root / "Preprocessed_EEG"))
    cache = args.cache or str(root / "cache" / CACHE_NAME)
    if args.headers_only:
        rows = raw_index(raw)
        print("Raw only:", len(rows), sum(x[2] for x in rows.values()),
              fingerprint(sorted((*k, y, length) for k, (_, y, length) in rows.items())))
        return
    if args.build:
        build_cache(str(raw), cache)
    report = audit(cache, raw)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
