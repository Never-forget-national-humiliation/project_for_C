# -*- coding: utf-8 -*-
"""
BADG-Former · SEED 跨被试 LOSO 训练入口。

用法（服务器）：
    cd /root/autodl-tmp/project_for_C
    PYTHONPATH=code python -m src.training.train_loso \
        --cache $DATA_ROOT/SEED/cache/seed_de_1s_padded.npz \
        --out results/SEED_LOSO/BADGFormer_seed2024 \
        --epochs 30 --batch-size 16 --seed 2024

产物（论文出图必需）：
    metrics.json     逐被试 acc / F1、混淆矩阵、每类 F1、参数量
    predictions.npy  测试集预测
    labels.npy       测试集真值
    features.npy     融合层特征
    band_gates.npy   逐频段门控权重
    adjacency.npy    平均学习邻接 (F, C, C)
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

# 注意：项目目录名 code 与 Python 标准库 code 冲突，
# 因此把 code/ 作为导入根，用 src.xxx 而不是 code.src.xxx。
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.data.seed_dataset import build_cache, SEEDTrials  # noqa: E402
from src.models.badgformer import BADGFormer  # noqa: E402
from src.losses.objectives import (  # noqa: E402
    SupConLoss, PrototypeLoss, graph_sparsity_penalty, graph_temporal_smoothness,
)


class TrialDataset(Dataset):
    """crop_ratio < 1 时，训练阶段随机裁剪时间维（数据增强，抑制过拟合）。"""

    def __init__(self, base: SEEDTrials, indices, crop_ratio: float = 1.0,
                 train: bool = False, repeat: int = 1):
        self.base = base
        # repeat>1：同一 trial 重复多次，每次随机裁剪不同片段，
        # 把"210 个 trial"放大成"210*repeat 个训练样本"（对抗过拟合）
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


def evaluate(model, loader, device, num_classes):
    model.eval()
    preds, labels, feats, gates = [], [], [], []
    with torch.no_grad():
        for x, y, time_mask in loader:
            x = x.to(device)
            time_mask = time_mask.to(device=device, dtype=torch.bool)
            logits, aux = model(x, time_mask=time_mask, return_aux=True)
            preds.append(logits.argmax(1).cpu().numpy())
            labels.append(np.asarray(y))
            feats.append(aux["features"].cpu().numpy())
            gates.append(aux["band_gates"].cpu().numpy())
    preds = np.concatenate(preds)
    labels = np.concatenate(labels)
    feats = np.concatenate(feats)
    gates = np.concatenate(gates)
    acc = accuracy_score(labels, preds)
    mf1 = f1_score(labels, preds, average="macro", zero_division=0)
    cm = confusion_matrix(labels, preds, labels=list(range(num_classes)))
    return acc, mf1, cm, preds, labels, feats, gates


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default=os.environ.get("DATA_ROOT", "/root/autodl-tmp"))
    p.add_argument("--cache", default=None)
    p.add_argument("--force-cache", action="store_true",
                   help="从原始 .mat 重建缓存，保留每个 trial 的全部窗口")
    p.add_argument("--out", default="results/SEED_LOSO/BADGFormer")
    p.add_argument("--epochs", type=int, default=30)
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
    args = p.parse_args()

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
        print("[警告] 硬 top-k 与 topk_tail 同时开启：top-k 之外的质量恒为 0，"
              "该惩罚没有梯度。如需在硬 top-k 内继续锐化，请用 --sparse-mode entropy。")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    cache = args.cache or os.path.join(args.data_root, "SEED", "cache", "seed_de_1s_padded.npz")
    build_cache(os.path.join(args.data_root, "SEED", "Preprocessed_EEG"),
                cache, force=args.force_cache)
    sessions = [int(s) for s in args.sessions.split(",") if s.strip()]
    base = SEEDTrials(cache, sessions=sessions)
    if len(base) == 0:
        raise ValueError(f"sessions={sessions} 筛选后没有 trial")
    print(f"[数据] 使用 session {sessions}")

    subjects = sorted(np.unique(base.subject).tolist())
    if args.subjects:
        subjects = [int(s) for s in args.subjects.split(",")]
        missing = sorted(set(subjects) - set(np.unique(base.subject).tolist()))
        if missing:
            raise ValueError(f"指定被试不存在于当前缓存: {missing}")
    if args.debug:
        subjects = subjects[:2]
        args.epochs = 1

    print(f"[数据] {len(base)} trials, 被试 {subjects}, 特征 {base.X.shape[1:]}, "
          f"有效窗口 {int(base.lengths.min())}..{int(base.lengths.max())}")

    os.makedirs(args.out, exist_ok=True)
    per_subject = {}
    all_preds, all_labels, all_feats, all_gates = [], [], [], []
    adj_sum = None
    adj_count = None
    t0 = time.time()

    for fold, test_subj in enumerate(subjects, 1):
        train_all = np.where(base.subject != test_subj)[0]
        test_idx = np.where(base.subject == test_subj)[0]

        # ---- 内层验证：只从源被试里划，目标被试绝不参与（protocol_v2）----
        val_idx = np.array([], dtype=int)
        val_subj = None
        src_subjects = sorted(np.unique(base.subject[train_all]).tolist())
        if args.val_subjects > 0 and len(src_subjects) > 1:
            k_val = min(args.val_subjects, len(src_subjects) - 1)
            # 确定性轮换：第 fold 折留出 src_subjects[(fold-1) % n] 起的 k_val 个
            start = (fold - 1) % len(src_subjects)
            val_subj = [src_subjects[(start + i) % len(src_subjects)] for i in range(k_val)]
            val_idx = np.where(np.isin(base.subject, val_subj))[0]
            train_idx = np.setdiff1d(train_all, val_idx)
        else:
            train_idx = train_all

        train_loader = DataLoader(
            TrialDataset(base, train_idx, crop_ratio=args.crop_ratio, train=True,
                         repeat=args.repeat),
            batch_size=args.batch_size, shuffle=True, num_workers=2, drop_last=False)
        test_loader = DataLoader(TrialDataset(base, test_idx), batch_size=args.batch_size,
                                 shuffle=False, num_workers=2)
        val_loader = None
        if len(val_idx) > 0:
            val_loader = DataLoader(TrialDataset(base, val_idx), batch_size=args.batch_size,
                                    shuffle=False, num_workers=2)
            print(f"[折 {fold}] 测试 {test_subj} | 内部验证(源) {val_subj} "
                  f"| 训练 {len(train_idx)} / 验证 {len(val_idx)} trials")

        model = BADGFormer(
            n_channels=base.X.shape[2], n_bands=base.X.shape[3],
            num_classes=args.num_classes, d_model=args.d_model,
            gcn_hidden=args.gcn_hidden, t_layers=args.t_layers,
            graph_stride=args.graph_stride, dropout=args.dropout,
            fc_topk=args.fc_topk, graph_topk=args.graph_topk,
            use_graph=not args.no_graph, band_fusion=args.band_fusion,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        ce = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
        supcon = SupConLoss().to(device)
        proto = PrototypeLoss(args.num_classes, args.d_model).to(device)

        best = {"score": -1.0, "ep": 0, "state": None, "val_f1": None}

        for ep in range(1, args.epochs + 1):
            model.train()
            total, nb = 0.0, 0
            for x, y, time_mask in train_loader:
                x = x.to(device)
                y = y.to(device).long()
                time_mask = time_mask.to(device=device, dtype=torch.bool)
                logits, aux = model(x, time_mask=time_mask, return_aux=True)
                loss = ce(logits, y)
                if args.lambda_supcon > 0:
                    loss = loss + args.lambda_supcon * supcon(
                        torch.nn.functional.normalize(aux["features"], dim=-1), y)
                if args.lambda_proto > 0:
                    proto.update(aux["features"], y)
                    loss = loss + args.lambda_proto * proto(aux["features"], y)
                if args.lambda_sparse > 0:
                    # 注意：ℓ2,1 在 logits 或概率上都推向均匀，不是稀疏正则。
                    # 默认改用 top-k 尾部质量（见 objectives.graph_sparsity_penalty）。
                    pen = graph_sparsity_penalty(
                        args.sparse_mode, aux.get("a_logits"), aux.get("a_learn"),
                        k=args.sparse_k, masks=aux.get("graph_masks"))
                    if pen is not None:
                        loss = loss + args.lambda_sparse * pen
                if args.lambda_temporal > 0:
                    loss = loss + args.lambda_temporal * sum(
                        graph_temporal_smoothness(a, m)
                        for a, m in zip(aux["a_learn"], aux["graph_masks"])
                    ) / len(aux["a_learn"])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                total += loss.item(); nb += 1
            if args.debug or ep % 5 == 0 or ep == args.epochs:
                print(f"  [折 {fold}] subj {test_subj} ep {ep}/{args.epochs} loss {total/max(nb,1):.4f}")
            # 内部验证选 epoch：只用源被试，测试被试不进这一步
            if val_loader is not None:
                v_acc, v_f1, *_ = evaluate(model, val_loader, device, args.num_classes)
                score = v_f1 if args.select_metric == "macro_f1" else v_acc
                if score > best["score"]:
                    best.update(score=float(score), ep=ep, val_f1=float(v_f1),
                                state={k: v.detach().cpu().clone()
                                       for k, v in model.state_dict().items()})
                if args.debug or ep % 5 == 0 or ep == args.epochs:
                    print(f"      [验证] acc {v_acc:.4f} f1 {v_f1:.4f} "
                          f"| best ep {best['ep']} f1 {best['val_f1']:.4f}")

        if best["state"] is not None:
            model.load_state_dict(best["state"])
            print(f"[折 {fold}] 载入内部验证最优 epoch {best['ep']} "
                  f"({args.select_metric}={best['score']:.4f})")

        acc, mf1, cm, preds, labels, feats, gates = evaluate(
            model, test_loader, device, args.num_classes)

        # 训练集表现（判断欠拟合/过拟合）
        sub_idx = train_idx[: min(160, len(train_idx))]
        tr_loader = DataLoader(TrialDataset(base, sub_idx), batch_size=args.batch_size,
                               shuffle=False, num_workers=0)
        tr_acc, tr_f1, *_ = evaluate(model, tr_loader, device, args.num_classes)

        per_subject[str(test_subj)] = {
            "acc": round(float(acc), 4), "macro_f1": round(float(mf1), 4),
            "train_acc": round(float(tr_acc), 4),
            "val_subjects": val_subj,
            "best_epoch": best["ep"] or None,
            "val_f1_at_best": None if best["val_f1"] is None else round(best["val_f1"], 4),
        }
        print(f"[折 {fold}] 被试 {test_subj}: test acc {acc:.4f} | f1 {mf1:.4f} | train acc {tr_acc:.4f}")

        all_preds.append(preds); all_labels.append(labels)
        all_feats.append(feats); all_gates.append(gates)

        if adj_sum is None:
            adj_sum = np.zeros((base.X.shape[3], base.X.shape[2], base.X.shape[2]), dtype=np.float64)
            adj_count = np.zeros(base.X.shape[3], dtype=np.float64)
        model.eval()
        with torch.no_grad():
            for xb, _yb, xmask in test_loader:
                xb = xb.to(device)
                xmask = xmask.to(device=device, dtype=torch.bool)
                _, aux = model(xb, time_mask=xmask, return_aux=True)
                for bi, (a, amask) in enumerate(zip(aux["a_learn"], aux["graph_masks"])):
                    valid = amask.bool()
                    if bool(valid.any()):
                        adj_sum[bi] += a[valid].sum(dim=0).cpu().numpy()
                        adj_count[bi] += float(valid.sum().item())

    accs = [v["acc"] for v in per_subject.values()]
    f1s = [v["macro_f1"] for v in per_subject.values()]
    preds = np.concatenate(all_preds); labels = np.concatenate(all_labels)
    feats = np.concatenate(all_feats); gates = np.concatenate(all_gates)
    cm = confusion_matrix(labels, preds, labels=list(range(args.num_classes)))

    n_params = sum(p.numel() for p in model.parameters())
    metrics = {
        "model": "BADGFormer",
        "dataset": "SEED",
        "protocol": "loso",
        "seed": args.seed,
        "epochs": args.epochs,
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
    if adj_sum is not None:
        denom = np.maximum(adj_count[:, None, None], 1.0)
        np.save(os.path.join(args.out, "adjacency.npy"), (adj_sum / denom).astype(np.float32))

    print(f"\n===== 完成 =====")
    print(f"mean acc {metrics['mean_acc']} ± {metrics['std_acc']}")
    print(f"mean f1  {metrics['mean_f1']} ± {metrics['std_f1']}")
    print(f"参数 {n_params/1e6:.2f} M | 用时 {metrics['train_time_min']} 分钟")
    print(f"产物: {args.out}")


if __name__ == "__main__":
    main()

