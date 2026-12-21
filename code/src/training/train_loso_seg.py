# -*- coding: utf-8 -*-
"""
BADG-Former · 窗口级（segment-level）LOSO 训练。

该入口保留用于历史复现，主实验请使用 train_loso.py。

与 train_loso.py 的区别：
- 每个样本是一个长度为 K 的片段（默认 K=16），而不是整个 trial
- 训练样本数从 ~210 放大到 ~2000+，与 LibEER 基线的窗口级训练对齐
- 测试时把同一 trial 的所有片段 logits 取平均，再按 trial 计算指标

用法：
    PYTHONPATH=code python -u -m src.training.train_loso_seg \
        --out results/SEED_LOSO/BADGFormer-SEG_seed2024 \
        --seg-len 16 --epochs 40 --batch-size 64
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.data.seed_dataset import build_cache, SEEDTrials  # noqa: E402
from src.data.segments import build_segments  # noqa: E402
from src.models.badgformer import BADGFormer  # noqa: E402
from src.models.dgcnn_band import DGCNNBand  # noqa: E402


class SegDataset(Dataset):
    def __init__(self, segs, labels, tids, fcs):
        self.segs, self.labels, self.tids, self.fcs = segs, labels, tids, fcs

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return (torch.from_numpy(self.segs[i]), int(self.labels[i]),
                int(self.tids[i]), torch.from_numpy(self.fcs[i]))


def evaluate_segments(model, loader, device, num_classes):
    """按 trial 聚合片段 logits 后计算指标。"""
    model.eval()
    logits_by_tid = {}
    feats_by_tid = {}
    gates_by_tid = {}
    labels_by_tid = {}
    with torch.no_grad():
        for seg, y, tid, fc in loader:
            seg, fc = seg.to(device), fc.to(device)
            logits, aux = model(seg, fc=fc, return_aux=True)
            logits = logits.cpu().numpy()
            feats = aux["features"].cpu().numpy()
            gates = aux["band_gates"].cpu().numpy()
            for j, t in enumerate(tid.numpy()):
                logits_by_tid.setdefault(t, []).append(logits[j])
                feats_by_tid.setdefault(t, []).append(feats[j])
                gates_by_tid.setdefault(t, []).append(gates[j])
                labels_by_tid[t] = int(y[j])

    tids = sorted(logits_by_tid)
    preds = np.array([np.mean(logits_by_tid[t], axis=0).argmax() for t in tids])
    labels = np.array([labels_by_tid[t] for t in tids])
    feats = np.stack([np.mean(feats_by_tid[t], axis=0) for t in tids])
    gates = np.stack([np.mean(gates_by_tid[t], axis=0) for t in tids])
    acc = accuracy_score(labels, preds)
    mf1 = f1_score(labels, preds, average="macro", zero_division=0)
    cm = confusion_matrix(labels, preds, labels=list(range(num_classes)))
    return acc, mf1, cm, preds, labels, feats, gates


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "/root/autodl-tmp"))
    p.add_argument("--cache", default=None)
    p.add_argument("--force-cache", action="store_true")
    p.add_argument("--out", default="results/SEED_LOSO/BADGFormer-SEG")
    p.add_argument("--sessions", default="1")
    p.add_argument("--seg-len", type=int, default=16)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num-classes", type=int, default=3)
    p.add_argument("--d-model", type=int, default=64)
    p.add_argument("--gcn-hidden", type=int, default=32)
    p.add_argument("--t-layers", type=int, default=2)
    p.add_argument("--graph-stride", type=int, default=2)
    p.add_argument("--subjects", default=None)
    p.add_argument("--model", default="badg", choices=["badg", "dgcnn_band"],
                   help="badg=BADG-Former；dgcnn_band=逐频段 DGCNN 骨架")
    p.add_argument("--smooth", type=int, default=0,
                   help="时间维滑动平均窗口（近似 LDS 平滑）；0 表示不平滑")
    p.add_argument("--debug", action="store_true")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    cache = args.cache or os.path.join(args.data_root, "SEED", "cache", "seed_de_1s_padded.npz")
    if not os.path.exists(cache) or args.force_cache:
        build_cache(os.path.join(args.data_root, "SEED", "Preprocessed_EEG"),
                    cache, force=args.force_cache)
    sessions = [int(s) for s in args.sessions.split(",") if s.strip()]
    base = SEEDTrials(cache, sessions=sessions)
    print("[提示] train_loso_seg.py 为历史复现入口，主实验请使用 train_loso.py。")

    # 时间维平滑（近似 LibEER 的 LDS 平滑）
    if args.smooth and args.smooth > 1:
        from scipy.ndimage import uniform_filter1d
        valid = base.window_mask.astype(np.float32)
        numerator = uniform_filter1d(
            base.X * valid[:, :, None, None], size=args.smooth, axis=1, mode="nearest"
        )
        denominator = uniform_filter1d(valid, size=args.smooth, axis=1, mode="nearest")
        base.X = (numerator / np.maximum(denominator[:, :, None, None], 1e-6)).astype(np.float32)
        base.X[~base.window_mask] = 0.0
        print(f"[数据] 已做时间平滑，窗口={args.smooth}")

    subjects = sorted(np.unique(base.subject).tolist())
    if args.subjects:
        subjects = [int(s) for s in args.subjects.split(",")]
    if args.debug:
        subjects = subjects[:2]
        args.epochs = 1

    os.makedirs(args.out, exist_ok=True)
    per_subject = {}
    all_preds, all_labels, all_feats, all_gates = [], [], [], []
    t0 = time.time()

    for fold, test_subj in enumerate(subjects, 1):
        tr_idx = np.where(base.subject != test_subj)[0]
        te_idx = np.where(base.subject == test_subj)[0]
        tr_segs, tr_y, tr_tid, tr_fc = build_segments(
            base.X, base.y, tr_idx, args.seg_len, lengths=base.lengths
        )
        te_segs, te_y, te_tid, te_fc = build_segments(
            base.X, base.y, te_idx, args.seg_len, lengths=base.lengths
        )
        tr_loader = DataLoader(SegDataset(tr_segs, tr_y, tr_tid, tr_fc),
                               batch_size=args.batch_size, shuffle=True,
                               num_workers=2, drop_last=False)
        te_loader = DataLoader(SegDataset(te_segs, te_y, te_tid, te_fc),
                               batch_size=args.batch_size, shuffle=False,
                               num_workers=2)

        if args.model == "dgcnn_band":
            model = DGCNNBand(
                num_electrodes=base.X.shape[2], n_bands=base.X.shape[3],
                num_classes=args.num_classes, k=2, hidden=args.gcn_hidden,
                dropout=args.dropout,
            ).to(device)
        else:
            model = BADGFormer(
                n_channels=base.X.shape[2], n_bands=base.X.shape[3],
                num_classes=args.num_classes, d_model=args.d_model,
                gcn_hidden=args.gcn_hidden, t_layers=args.t_layers,
                graph_stride=args.graph_stride, dropout=args.dropout,
            ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        ce = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

        for ep in range(1, args.epochs + 1):
            model.train()
            total, nb = 0.0, 0
            for seg, y, _tid, fc in tr_loader:
                seg, y, fc = seg.to(device), y.to(device), fc.to(device)
                logits = model(seg, fc=fc)
                loss = ce(logits, y)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                total += loss.item(); nb += 1
            if args.debug or ep % 10 == 0 or ep == args.epochs:
                print(f"  [折 {fold}] subj {test_subj} ep {ep}/{args.epochs} loss {total/max(nb,1):.4f}", flush=True)

        acc, mf1, cm, preds, labels, feats, gates = evaluate_segments(
            model, te_loader, device, args.num_classes)
        per_subject[str(test_subj)] = {"acc": round(float(acc), 4), "macro_f1": round(float(mf1), 4)}
        print(f"[折 {fold}] 被试 {test_subj}: acc {acc:.4f} | macro-F1 {mf1:.4f} | 训练片段 {len(tr_y)}", flush=True)

        all_preds.append(preds); all_labels.append(labels)
        all_feats.append(feats); all_gates.append(gates)

    accs = [v["acc"] for v in per_subject.values()]
    f1s = [v["macro_f1"] for v in per_subject.values()]
    preds = np.concatenate(all_preds); labels = np.concatenate(all_labels)
    feats = np.concatenate(all_feats); gates = np.concatenate(all_gates)
    cm = confusion_matrix(labels, preds, labels=list(range(args.num_classes)))
    n_params = sum(p.numel() for p in model.parameters())

    metrics = {
        "model": args.model, "dataset": "SEED", "protocol": "loso",
        "seed": args.seed, "seg_len": args.seg_len, "epochs": args.epochs,
        "per_subject": per_subject,
        "mean_acc": round(float(np.mean(accs)), 4),
        "std_acc": round(float(np.std(accs, ddof=1)), 4) if len(accs) > 1 else None,
        "mean_f1": round(float(np.mean(f1s)), 4),
        "std_f1": round(float(np.std(f1s, ddof=1)), 4) if len(f1s) > 1 else None,
        "confusion_matrix": cm.tolist(),
        "per_class_f1": f1_score(labels, preds, average=None, zero_division=0).tolist(),
        "params": int(n_params),
        "train_time_min": round((time.time() - t0) / 60, 2),
        "config": vars(args),
    }
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    np.save(os.path.join(args.out, "predictions.npy"), preds)
    np.save(os.path.join(args.out, "labels.npy"), labels)
    np.save(os.path.join(args.out, "features.npy"), feats)
    np.save(os.path.join(args.out, "band_gates.npy"), gates)

    print(f"\n===== 完成 =====")
    print(f"mean acc {metrics['mean_acc']} ± {metrics['std_acc']}")
    print(f"mean f1  {metrics['mean_f1']} ± {metrics['std_f1']}")
    print(f"参数 {n_params/1e6:.2f} M | 用时 {metrics['train_time_min']} 分钟")
    print(f"产物: {args.out}")


if __name__ == "__main__":
    main()

