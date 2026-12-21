"""SEED v3 trial-level LOSO. See docs/experiment_protocols.md."""
from __future__ import annotations

import argparse
import json
import os
import sys
import random
from pathlib import Path
from contextlib import redirect_stdout, redirect_stderr
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.data.seed_protocol import CACHE_NAME, SUBJECTS, audit, plan, prepare_view, sha256
from src.training.controls import (VARIANTS, LINEAR, WINDOW, Windows, fit_linear, linear_scores,
                                   network, optimizer)
from src.training.evidence import (ROOT, dump, make_rows, metadata, now, scores, summary, verify)

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from src.data.seed_dataset import build_cache, SEEDTrials  # noqa: E402
from src.losses.objectives import (  # noqa: E402
    SupConLoss, PrototypeLoss, graph_sparsity_penalty, graph_temporal_smoothness,
)


class TrialDataset(Dataset):
    """crop_ratio < 1 时，训练阶段随机裁剪时间维（数据增强，抑制过拟合）。"""

    def __init__(self, base: SEEDTrials, indices, crop_ratio: float = 1.0,
                 train: bool = False, repeat: int = 1):
        self.base = base
        # repeat>1：同一 trial 重复多次，每次随机裁剪不同片段，
        # 每折只重复当前训练集合中的 trial
        self.indices = np.repeat(np.asarray(indices), max(1, repeat))
        self.crop_ratio = crop_ratio
        self.train = train

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        index = int(self.indices[i])
        x, y = self.base[index]
        mask = self.base.mask_at(index).copy()
        if self.train and self.crop_ratio < 1.0:
            valid_t = int(mask.sum())
            crop = max(16, int(valid_t * self.crop_ratio))
            crop = min(crop, valid_t)
            start = np.random.randint(0, valid_t - crop + 1)
            cropped = np.zeros_like(x)
            cropped[:crop] = x[start:start + crop]
            x = cropped
            mask = np.zeros_like(mask)
            mask[:crop] = True
        return torch.from_numpy(x), y, torch.from_numpy(mask)


def options(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "/root/autodl-tmp"))
    p.add_argument("--cache", default=None)
    p.add_argument("--force-cache", action="store_true",
                   help="从原始 .mat 重建缓存，保留每个 trial 的全部窗口")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num-classes", type=int, default=3)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--gcn-hidden", type=int, default=32)
    p.add_argument("--t-layers", type=int, default=2)
    p.add_argument("--graph-stride", type=int, default=5)
    p.add_argument("--fc-topk", type=int, default=10)
    p.add_argument("--graph-topk", type=int, default=0,
                   help="可学习图 top-k，0 表示稠密图")
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--band-fusion", choices=["gate", "mean"], default="gate")
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--crop-ratio", type=float, default=1.0,
                   help="训练时随机裁剪时间维比例，如 0.8；1.0 表示不裁剪")
    p.add_argument("--repeat", type=int, default=1,
                   help="训练集重复采样倍数；配合 crop-ratio 放大有效样本数")
    # 损失开关
    p.add_argument("--lambda-supcon", type=float, default=0.0)
    p.add_argument("--lambda-proto", type=float, default=0.0)
    p.add_argument("--lambda-sparse", type=float, default=0.0)
    p.add_argument("--sparse-mode",
                   choices=["l21_logits", "l21_probs", "entropy", "topk_tail"],
                   default="topk_tail",
                   help="l21_logits=codex 原方案（不稀疏，仅对照）；topk_tail=推荐")
    p.add_argument("--sparse-k", type=int, default=10,
                   help="topk_tail 模式的 k")
    p.add_argument("--lambda-temporal", type=float, default=0.0)
    # 调试
    p.add_argument("--subjects", default=None, help="逗号分隔，如 1,2；默认全部 15")
    p.add_argument("--sessions", default="1", help="逗号分隔，默认 1（与 LibEER LOSO 对齐）；'1,2,3' 用全部")
    p.add_argument("--val-subjects", type=int, default=1,
                   help="每折从**源被试**中留几个做内部验证，用于选 epoch；0=不留（固定 epoch）")
    p.add_argument("--select-metric", choices=["macro_f1", "acc"], default="macro_f1",
                   help="内部验证选模型用的指标")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--variant", choices=["Custom", *LINEAR, *VARIANTS, *WINDOW], default="Custom")
    p.add_argument("--fixed-length", type=int, default=180)
    p.add_argument("--view", choices=["full", "fixed", "noise"], default="fixed")
    p.add_argument("--joint", action="store_true", help="joint subject + stimulus holdout")
    p.add_argument("--libeer", default=os.getenv("LIBEER_ROOT", str(ROOT / "code/baselines/LibEER/LibEER")))
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--temporal-scale", choices=["edge", "row"], default="edge")
    args = p.parse_args(argv)
    args.sessions = [int(z) for z in args.sessions.split(",")]
    args.subjects = [int(s) for s in args.subjects.split(",")] if args.subjects else list(SUBJECTS)
    if args.debug:
        args.subjects = args.subjects[:2]
        args.epochs = 1
        if "_smoke" not in Path(args.out).parts:
            p.error("Debug output must be under results/_smoke/")
    elif (args.subjects != list(SUBJECTS) or args.val_subjects != 1 or
          args.select_metric != "macro_f1" or "_smoke" in Path(args.out).parts):
        p.error("Formal runs require all 15 subjects, one source validation subject and macro_f1")
    args.graph_mode = "none" if args.no_graph else "full"
    if args.variant in VARIANTS:
        mode, args.band_fusion, args.graph_topk = VARIANTS[args.variant]
        args.no_graph = mode == "none"
        args.graph_mode = mode
    if args.variant != "Custom" and (args.crop_ratio != 1 or args.repeat != 1 or
            args.lambda_supcon or args.lambda_proto or args.lambda_sparse or
            (args.lambda_temporal and args.variant != "R3")):
        p.error("Invalid augmentation or regularizer for named control")
    if args.variant == "R3" and args.lambda_temporal <= 0:
        p.error("R3 requires a positive --lambda-temporal")
    if args.variant == "Duration" and args.view != "full":
        p.error("Duration requires --view full")
    if args.num_classes != 3 or min(args.graph_topk, args.fc_topk, args.num_workers) < 0:
        p.error("Invalid class count, top-k or worker count")
    if args.variant in LINEAR:
        args.epochs = 1
    if min(args.lambda_supcon, args.lambda_proto, args.lambda_sparse, args.lambda_temporal) < 0:
        p.error("Loss weights cannot be negative")
    if args.graph_stride < 1:
        p.error("--graph-stride 必须为正整数")
    if args.epochs < 1 or args.batch_size < 1 or args.repeat < 1:
        p.error("--epochs、--batch-size 和 --repeat 必须为正整数")
    if not 0 < args.crop_ratio <= 1:
        p.error("--crop-ratio 必须位于 (0, 1]")
    if args.val_subjects < 0:
        p.error("--val-subjects 不能为负数")
    if args.no_graph and (args.lambda_sparse > 0 or args.lambda_temporal > 0):
        p.error("--no-graph 不能同时启用图稀疏或图时序正则")

    if args.graph_topk > 0 and args.lambda_sparse > 0 and args.sparse_mode == "topk_tail":
        p.error(" 硬 top-k 与 topk_tail 同时开启：top-k 之外的质量恒为 0，"
              "该惩罚没有梯度。如需在硬 top-k 内继续锐化，请用 --sparse-mode entropy。")

    return args


def loader(args, base, idx, seed, training=False):
    data = (Windows(base, idx) if args.variant in WINDOW else
            TrialDataset(base, idx, args.crop_ratio, training, args.repeat if training else 1))
    return DataLoader(data, batch_size=args.batch_size, shuffle=training, num_workers=args.num_workers,
                      generator=torch.Generator().manual_seed(seed))


def log_epoch(out, fold, epoch, **info):
    event = dict(fold=fold, epoch=epoch, time_bjt=now(), **info)
    line = json.dumps(event, allow_nan=False)
    with (out / "epochs.jsonl").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


@torch.no_grad()
def predict(model, batches, args, details=False):
    model.eval()
    values, features, gates = [], [], []
    graphs, counts, entropies, degrees = [], [], [], []
    for x, _, mask in batches:
        logits, aux = model(x.to(args.device), time_mask=mask.to(args.device), return_aux=True)
        if not torch.isfinite(logits).all():
            raise ValueError("Nonfinite model scores")
        values.append(logits.cpu().numpy())
        if details and aux:
            features.append(aux["features"].cpu().numpy())
            gates.append(aux["band_gates"].cpu().numpy())
            if not args.no_graph and args.graph_mode in {"full", "learned"}:
                a = [x[m] for x, m in zip(aux["a_learn"], aux["graph_masks"])]
                graphs.append(torch.stack([x.sum(0) for x in a]).cpu().numpy())
                counts.append(len(a[0]))
                entropies.append([float(-(x * x.clamp_min(1e-20).log()).sum(-1).mean()) for x in a])
                degrees.append([float((x > 0).float().sum(-1).mean()) for x in a])
    values = np.concatenate(values)
    extra = {}
    if features:
        extra.update(features=np.concatenate(features), band_gates=np.concatenate(gates))
    if counts:
        extra.update(graph_sum=np.sum(graphs, axis=0), graph_count=sum(counts),
                     entropy=np.average(entropies, weights=counts, axis=0).tolist(),
                     degree=np.average(degrees, weights=counts, axis=0).tolist())
    if args.variant in WINDOW:
        lengths = batches.dataset.lengths
        extra["windows"] = values
        values = np.stack([x.mean(0) for x in np.split(values, np.cumsum(lengths)[:-1])])
    return values, extra


def grad_norm(term, params):
    grads = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
    return torch.stack([g.detach().square().sum() for g in grads if g is not None]).sum().sqrt()


def fit_neural(args, base, train, val, seed, fold, out, path):
    model = network(args, base).to(args.device)
    opt = optimizer(args, model)
    batches = loader(args, base, train, seed, True)
    validation = loader(args, base, val, seed) if len(val) else None
    ce = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    supcon = SupConLoss().to(args.device)
    proto = PrototypeLoss(3, args.d_model).to(args.device)
    best, epoch = -1., 0
    for ep in range(1, args.epochs+1):
        model.train()
        losses, diagnostics = [], {}
        for step, (x, y, mask) in enumerate(batches):
            x, y, mask = x.to(args.device), y.to(args.device).long(), mask.to(args.device)
            opt.zero_grad()
            logits, aux = model(x, time_mask=mask, return_aux=True)
            reg = 0.
            if args.variant in WINDOW:
                y, reg = model.regularize(y)
            cls = ce(logits, y)
            loss = cls + reg
            if args.lambda_supcon:
                loss = loss + args.lambda_supcon * supcon(nn.functional.normalize(aux["features"], dim=-1), y)
            if args.lambda_proto:
                proto.update(aux["features"], y)
                loss = loss + args.lambda_proto * proto(aux["features"], y)
            if args.lambda_sparse:
                loss = loss + args.lambda_sparse * graph_sparsity_penalty(
                    args.sparse_mode, aux["a_logits"], aux["a_learn"], k=args.sparse_k,
                    masks=aux["graph_masks"])
            if args.lambda_temporal or args.variant == "R2":
                raw = torch.stack([graph_temporal_smoothness(a, m)
                                   for a, m in zip(aux["a_learn"], aux["graph_masks"])]).mean()
                factor = x.shape[2] if args.temporal_scale == "row" else 1
                weighted = args.lambda_temporal * factor * raw
                if step == 0:
                    params = list(model.graphs.parameters())
                    diagnostics.update(ce=float(cls.detach()), raw_temporal=float(raw.detach()),
                                       weighted_temporal=float(weighted.detach()),
                                       ce_graph_grad=float(grad_norm(cls, params)),
                                       temporal_graph_grad=float(grad_norm(weighted, params)))
                loss = loss + weighted
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss: {fold}/{ep}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach()))
        val_metrics = None
        score = ep
        if validation is not None:
            val_scores, _ = predict(model, validation, args)
            val_metrics = scores(base.y[val], val_scores.argmax(1))
            score = val_metrics[args.select_metric]
        if score > best:
            best, epoch = score, ep
            # Keep best state in memory. Write one checkpoint per fold.
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log_epoch(out, fold, ep, loss=float(np.mean(losses)), val=val_metrics,
                  best_epoch=epoch, first_batch=diagnostics)
    torch.save(state, path)
    # This process just wrote this local state. Older CPU-only smoke environments
    # predate weights_only. Never open downloaded checkpoints here.
    import inspect
    kwargs = {"weights_only": True} if "weights_only" in inspect.signature(torch.load).parameters else {}
    model.load_state_dict(torch.load(path, map_location="cpu", **kwargs), strict=True)
    return model, epoch


def run_fold(args, base, indices, split, fold, out):
    seed = args.seed + split["subject"] * 10 + int(fold[-1])
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    train, val, test = (np.array([indices[uid] for uid in split[role]], dtype=int)
                        for role in ("train", "val", "test"))
    record, extra = dict(seed=seed, val_subjects=split["val_subjects"]), {}
    if args.variant in LINEAR:
        path = out / "weights" / (fold + ".npz")
        state = fit_linear(base, train, args.variant, seed)
        np.savez(path, **state)
        with np.load(path, allow_pickle=False) as loaded:
            predictions = linear_scores(loaded, base, test)
        epoch = 1
        log_epoch(out, fold, 1, solver=args.variant, selection="fixed",
                  iterations=state.get("n_iter", np.array([])).tolist())
        record["params"] = int(sum(x.size for x in state.values()))
    else:
        path = out / "weights" / (fold + ".pt")
        model, epoch = fit_neural(args, base, train, val, seed, fold, out, path)
        record["params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        predictions, extra = predict(model, loader(args, base, test, seed), args, details=True)
        if "windows" in extra:
            labels = np.repeat(base.y[test], base.lengths[test])
            window_logits = extra.pop("windows")
            np.savez_compressed(out / "windows" / (fold + ".npz"), logits=window_logits,
                                labels=labels, ids=np.repeat(split["test"], base.lengths[test]))
            record["window"] = scores(labels, window_logits.argmax(1))
        if "band_gates" in extra:
            g = extra["band_gates"]
            record.update(gate_mean=g.mean(0).tolist(), gate_sd=g.std(0).tolist())
        if "entropy" in extra:
            record.update(graph_entropy=extra["entropy"], graph_degree=extra["degree"])
        if hasattr(getattr(model, "graphs", None), "alpha"):
            record["mixture"] = model.graphs.alpha.detach().softmax(0).cpu().tolist()
    record.update(best_epoch=epoch, weight_sha256=sha256(path))
    print(f"{fold} selected epoch={epoch} weights={record['weight_sha256']}", flush=True)
    return make_rows(base, test, predictions, fold, args.variant), record, extra


def execute(args, base, report, out):
    splits = plan(args.sessions, args.subjects, args.joint, args.val_subjects)
    run = metadata(args, report, splits)
    dump(out / "run.json", run)
    dump(out / "splits.json", splits)
    print(json.dumps(run))
    (out / "weights").mkdir()
    if args.variant in WINDOW:
        (out / "windows").mkdir()
    rows, records, extras = [], {}, []
    indices = {uid: i for i, uid in enumerate(base.ids)}
    for fold, split in splits.items():
        current, records[fold], extra = run_fold(args, base, indices, split, fold, out)
        rows.extend(current)
        extras.append(extra)
    for key in ("features", "band_gates"):
        if key in extras[0]:
            np.save(out / (key + ".npy"), np.concatenate([x[key] for x in extras]))
    if "graph_sum" in extras[0]:
        np.save(out / "adjacency.npy", sum(x["graph_sum"] for x in extras) /
                sum(x["graph_count"] for x in extras))
    dump(out / "predictions.json", rows)
    np.save(out / "predictions.npy", [r["prediction"] for r in rows])
    np.save(out / "labels.npy", [r["label"] for r in rows])
    metrics = dict(**run, **summary(rows), folds=records, model=args.variant, seed=args.seed,
                   params=next(iter(records.values()))["params"], finished_bjt=now())
    dump(out / "metrics.json", metrics)
    print(f"trial ACC={metrics['mean_acc']} macro-F1={metrics['mean_f1']}")


class Tee:
    def __init__(self, screen, file):
        self.screen, self.file = screen, file

    def write(self, text):
        self.file.write(text)
        return self.screen.write(text)

    def flush(self):
        self.screen.flush()
        self.file.flush()


def main():
    args = options()
    root = Path(args.data_root) / "SEED"
    cache = args.cache or str(root / "cache" / CACHE_NAME)
    raw = os.getenv("SEED_EEG_DIR", str(root / "Preprocessed_EEG"))
    build_cache(raw, cache, force=args.force_cache)
    report = audit(cache, raw)
    base = prepare_view(SEEDTrials(cache, sessions=args.sessions), args.view, args.fixed_length, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    with (out / "run.log").open("x", encoding="utf-8", buffering=1) as file:
        with redirect_stdout(Tee(sys.stdout, file)), redirect_stderr(Tee(sys.stderr, file)):
            try:
                execute(args, base, report, out)
            except BaseException:
                import traceback
                traceback.print_exc()
                raise
    if not args.debug:
        from src.training.evidence import code_sha
        if code_sha(True) != json.loads((out / "run.json").read_text(encoding="utf-8"))["git_sha"]:
            raise RuntimeError("Source changed during the run")
    verify(out, sealing=True, smoke=args.debug)
    print("SMOKE ONLY" if args.debug else "LOCAL VERIFIED. GitHub publication still required.")


if __name__ == "__main__":
    main()
