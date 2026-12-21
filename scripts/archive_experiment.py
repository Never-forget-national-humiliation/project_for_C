"""Validate and publish only the evidence allowlist. Never upload caches or generic log directories."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from src.data.seed_protocol import sha256
from src.training.evidence import check, dump, now, read, verify

REPO = "Never-forget-national-humiliation/project_for_C"


def pack(out, dest):
    manifest = verify(out)
    names = ["manifest.json", *sorted(manifest["files"])]
    with zipfile.ZipFile(dest, "x") as archive:
        for name in names:
            # Stable bytes even when copying from AutoDL to another OS.
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o600 << 16
            with (out / name).open("rb") as src, archive.open(entry, "w") as dst:
                shutil.copyfileobj(src, dst)
    check(dest.stat().st_size < 2**31, "Archive too large for one asset")
    with zipfile.ZipFile(dest) as archive:
        for name, digest in manifest["files"].items():
            check(hashlib.sha256(archive.read(name)).hexdigest() == digest, f"Changed during packing: {name}")
        check(json.loads(archive.read("manifest.json")) == manifest, "Changed manifest")


def verify_zip(path, tag, commit, digest):
    """Treat downloaded files as data. Never torch.load or execute any archive member."""
    check(sha256(path) == digest, "Bad ZIP digest")
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(path) as archive:
        root = Path(tmp)
        entries = archive.infolist()
        check(len(entries) == len(set(archive.namelist())) <= 200, "Repeated or excessive files")
        check(sum(f.file_size for f in entries) < 2**31, "Oversized archive")
        for member in entries:
            check(re.fullmatch(r"(?:(?:weights|windows)/)?[A-Za-z0-9_]+\.[a-z0-9]+",
                               member.filename), "Invalid archive path")
            dest = root / member.filename
            dest.parent.mkdir(exist_ok=True)
            with archive.open(member) as src, dest.open("xb") as dst:
                shutil.copyfileobj(src, dst)
        check(tag == "seed-v3-" + sha256(root / "manifest.json")[:24], "Wrong tag")
        manifest = verify(root)
        check(manifest["git_sha"] == commit and
              set(archive.namelist()) == {"manifest.json", *manifest["files"]}, "Release mismatch")
        stats = read(root / "metrics.json")
        return {k: stats[k] for k in ("model", "seed", "git_sha", "config_hash", "mean_acc", "mean_f1")}


def review(tag):
    check(re.fullmatch("seed-v3-[a-f0-9]{24}", tag), "Invalid tag")
    body = gh("release", "view", tag, "-R", REPO, "--json", "body", "--jq", ".body")
    match = re.search(r"ZIP SHA-256 ([0-9a-f]{64})\.", body)
    check(match, "Release lacks a digest")
    commit = gh("api", f"repos/{REPO}/git/ref/tags/{tag}", "--jq", ".object.sha")
    with tempfile.TemporaryDirectory() as tmp:
        gh("release", "download", tag, "-R", REPO, "-p", "evidence.zip", "-D", tmp)
        return verify_zip(Path(tmp) / "evidence.zip", tag, commit, match.group(1))


def gh(*args):
    if not shutil.which("gh"):
        raise RuntimeError("GitHub CLI missing. Install gh or explicitly stage with --stage-only.")
    import os
    result = subprocess.run(["gh", *args], encoding="utf-8", capture_output=True,
                            env={**os.environ, "GH_HOST": "github.com", "GH_PROMPT_DISABLED": "1"},
                            check=False)
    if result.returncode:
        raise RuntimeError(f"GitHub CLI {args[0]} failed. Check gh auth status, permissions and network.\n"
                           + result.stderr[:600])
    return result.stdout.strip()


def preflight():
    gh("auth", "status", "--hostname", "github.com")
    access = gh("api", "repos/" + REPO, "--jq", ".permissions.push")
    check(access == "true", "GitHub repository write access required")


def confirm(tag, name, digest, commit):
    ref = gh("api", f"repos/{REPO}/git/ref/tags/{tag}", "--jq", ".object.sha")
    check(ref == commit, "Release tag points to a different commit")
    with tempfile.TemporaryDirectory() as tmp:
        gh("release", "download", tag, "-R", REPO, "-p", name, "-D", tmp)
        verify_zip(Path(tmp) / name, tag, commit, digest)


def publish(out):
    out = Path(out)
    manifest = verify(out)
    run = read(out / "run.json")
    cfg = run["config"]
    commit = manifest["git_sha"]
    preflight()
    tag = "seed-v3-" + sha256(out / "manifest.json")[:24]
    stamp = run["created_bjt"][:16].replace("T", "-")
    title = f"{stamp} BJT | {cfg['variant']} {cfg['view']} seed {cfg['seed']}"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "evidence.zip"
        pack(out, path)
        digest = sha256(path)
        try:
            view = json.loads(gh("release", "view", tag, "-R", REPO, "--json", "assets"))
        except RuntimeError:
            # Never replace a release or overwrite an existing asset.
            gh("release", "create", tag, "-R", REPO, "--target", commit, "--prerelease",
               "--latest=false", "--title", title, "--notes",
               f"SEED-P3-v3. Code {commit}. Config {run['config_hash']}. ZIP SHA-256 {digest}.")
            view = {"assets": []}
        check(gh("api", f"repos/{REPO}/git/ref/tags/{tag}", "--jq", ".object.sha") == commit,
              "Unexpected existing tag")
        if path.name not in [a["name"] for a in view["assets"]]:
            gh("release", "upload", tag, "-R", REPO, str(path))
        confirm(tag, path.name, digest, commit)
    receipt = dict(repo=REPO, tag=tag, commit=commit, sha256=digest, verified_bjt=now(),
                   url=f"https://github.com/{REPO}/releases/tag/{tag}",
                   manifest_sha256=sha256(out / "manifest.json"))
    dump(out / "github_receipt.json", receipt)
    print("GITHUB VERIFIED", receipt["url"])


def receipt(out, remote=False):
    manifest = verify(out)
    r = read(out / "github_receipt.json")
    digest = sha256(out / "manifest.json")
    check(r["manifest_sha256"] == digest and r["repo"] == REPO and
          r["commit"] == manifest["git_sha"] and r["tag"] == "seed-v3-" + digest[:24],
          "Stale GitHub receipt")
    if remote:
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "evidence.zip"
            pack(out, local)
            check(sha256(local) == r["sha256"], "Local evidence differs from GitHub receipt")
        confirm(r["tag"], "evidence.zip", r["sha256"], r["commit"])
    return r


def historical(root):
    for path in sorted(root.glob("*/metrics.json")):
        out = path.parent
        missing = [f for f in ("predictions.npy", "labels.npy", "predictions.json", "run.log",
                               "epochs.jsonl", "splits.json", "manifest.json", "github_receipt.json")
                   if not (out / f).is_file()]
        n = len(list(out.glob("weights/*.pt"))) + len(list(out.glob("weights/*.npz")))
        if not missing:
            try:
                receipt(out)
            except (ValueError, KeyError, OSError) as e:
                missing.append(str(e))
        print(json.dumps(dict(directory=out.name, missing_v3=missing, weights=n), ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["review", "verify", "publish", "check-remote", "publish-all", "historical"])
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    if args.action == "review":
        print(review(str(args.path)))
    elif args.action == "historical":
        historical(args.path)
    elif args.action == "publish-all":
        paths = sorted(args.path.rglob("manifest.json"))
        partial = [p.parent for p in args.path.rglob("run.json") if not (p.parent / "manifest.json").exists()]
        check(not partial, f"Unsealed experiments: {partial}. Preserve them separately and retry.")
        check(paths, "No sealed runs found")
        formal = [p.parent for p in paths if read(p.parent / "run.json")["kind"] == "formal"]
        check(formal, "No formal experiments found")
        for out in formal:
            if (out / "github_receipt.json").exists():
                receipt(out, remote=True)
            else:
                publish(out)
    elif args.action == "publish":
        publish(args.path)
    elif args.action == "check-remote":
        print(receipt(args.path, remote=True)["url"])
    else:
        verify(args.path)
        print("Local evidence verified")


if __name__ == "__main__":
    main()
