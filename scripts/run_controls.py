"""Plan, run, resume and publish a frozen SEED control matrix."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

from archive_experiment import preflight, publish, receipt
from src.data.seed_protocol import CACHE_NAME, sha256
from src.training.evidence import ROOT, check, code_sha, read, verify, now

SEEDS = tuple(range(2024, 2029))
MAIN = ("B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "Static")
STAGES = {
    "diagnostics": [("Duration", "full"), ("B2", "full"), ("B2", "noise"),
                    ("B7", "full"), ("B7", "noise"), ("B2", "fixed"), ("B7", "fixed")],
    "controls": [(v, "fixed") for v in MAIN],
    "libeer": [("DGCNN", "fixed"), ("RGNN", "fixed")],
    "joint": [(v, "fixed") for v in ("B0", "B1", "B2", "Static", "B7")],
    "temporal": [("R2", "fixed"), ("R3", "fixed")],
}


def matrix(args):
    variants = args.variants.split(",") if args.variants else None
    if variants:
        check(set(variants) <= {v for v, _ in STAGES[args.stage]}, "Unknown variant for stage")
    for seed in args.seeds:
        for variant, view in STAGES[args.stage]:
            if variants and variant not in variants:
                continue
            scales = [("edge", .001), ("row", .01), ("row", .1), ("row", 1.), ("row", 10.)]
            for scale, weight in scales if variant == "R3" else [("edge", 0.)]:
                name = f"{variant}-{view}-s{args.sessions.replace(',', '')}-seed{seed}"
                if weight:
                    name += f"-{scale}-{weight:g}"
                if args.stage == "joint":
                    name += "-joint"
                flags = ["--variant", variant, "--view", view, "--seed", str(seed),
                         "--sessions", args.sessions, "--epochs", "60", "--batch-size",
                         "32" if variant in ("DGCNN", "RGNN") else "16",
                         "--fixed-length", "180", "--temporal-scale", scale,
                         "--lambda-temporal", str(weight), "--device", args.device]
                if args.stage == "joint":
                    flags += ["--joint"]
                if args.smoke:
                    flags += ["--debug", "--subjects", "1"]
                yield name, flags


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=STAGES)
    p.add_argument("--execute", action="store_true", help="otherwise print plan only")
    p.add_argument("--stage-only", action="store_true", help="local archive pending GitHub publication")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seeds", default="2024", help="2024 or comma-separated 2024..2028 or all")
    p.add_argument("--sessions", choices=["1", "1,2,3"], default="1")
    p.add_argument("--variants", help="comma-separated subset of stage")
    p.add_argument("--device", default="cuda")
    p.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "/root/autodl-tmp"))
    p.add_argument("--output-root", type=Path, default=ROOT / "results")
    p.add_argument("--batch-id", default="first")
    args = p.parse_args()
    args.seeds = SEEDS if args.seeds == "all" else tuple(map(int, args.seeds.split(",")))
    check(len(set(args.seeds)) == len(args.seeds) and set(args.seeds) <= set(SEEDS), "Invalid seeds")
    check(args.batch_id.replace("-", "").replace("_", "").isalnum(), "Invalid batch ID")
    tasks = list(matrix(args))
    check(tasks, "No experiments selected")
    print("Planned runs:", len(tasks), flush=True)
    for name, _ in tasks:
        print(name)
    if not args.execute:
        return
    online = not args.smoke and not args.stage_only
    if online:
        preflight()
    commit = code_sha(not args.smoke)
    if args.stage == "libeer":
        from src.training.controls import libeer_files
        for name, flags in tasks:
            libeer_files(os.getenv("LIBEER_ROOT", str(ROOT / "code/baselines/LibEER/LibEER")), flags[1])
    prefix = "_smoke" if args.smoke else "SEED_v3"
    dest = args.output_root.resolve() / prefix / args.batch_id
    data = Path(args.data_root).resolve()
    cache = Path(os.getenv("SEED_CACHE", data / "SEED/cache" / CACHE_NAME)).resolve()
    env = {**os.environ, "PYTHONPATH": str(ROOT / "code")}
    # The training process never needs release credentials.
    for key in ("GH_TOKEN", "GITHUB_TOKEN"):
        env.pop(key, None)
    subprocess.run([sys.executable, "scripts/dataset_audit.py", "--data-root", str(data),
                    "--cache", str(cache), "--build", "--out", str(dest / "audit.json")],
                   check=True, cwd=ROOT, env=env)
    for name, flags in tasks:
        out = dest / name
        print(now(), name, flush=True)
        if out.exists():
            check((out / "manifest.json").is_file(),
                  f"Interrupted run at {out}. Preserve that folder separately before retrying or use --batch-id.")
            verify(out, smoke=args.smoke)
            run = read(out / "run.json")
            check(run["git_sha"] == commit and run["audit"]["cache_sha256"] == sha256(cache)
                  and run["config"]["device"] == args.device, "Changed code, data or device. Use new --batch-id")
            from src.training.train_loso import options
            from src.training.evidence import metadata
            cfg = options(["--out", str(out), *flags])
            check(metadata(cfg, run["audit"], read(out / "splits.json"))["config_hash"] == run["config_hash"],
                  "Run config mismatch. Use new --batch-id")
            print("Verified local evidence", out)
        else:
            subprocess.run([sys.executable, "-u", "-m", "src.training.train_loso",
                            "--data-root", str(data), "--cache", str(cache), "--out", str(out), *flags],
                           cwd=ROOT, env=env, check=True)
            verify(out, smoke=args.smoke)
        if online:
            if (out / "github_receipt.json").exists():
                receipt(out, remote=True)
            else:
                publish(out)
    print("SMOKE ONLY" if args.smoke else "GITHUB VERIFIED" if online else "PENDING GITHUB UPLOAD", dest)


if __name__ == "__main__":
    main()
