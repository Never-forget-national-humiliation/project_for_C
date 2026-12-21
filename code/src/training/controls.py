"""Frozen controls. Single-trial DE for all models. No target data at fit time."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import warnings

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from torch import nn
from torch.utils.data import Dataset

from src.data.seed_protocol import sha256
from src.models.badgformer import BADGFormer

# (graph, fusion, graph top-k). B4..B7 hold the R0 mean fusion constant.
VARIANTS = {
    "B2": ("none", "mean", 0), "B3": ("none", "gate", 0),
    "B4": ("prior", "mean", 0), "B5": ("fc", "mean", 0),
    "B6": ("learned", "mean", 0), "B7": ("full", "mean", 0),
    "Static": ("static", "mean", 0),
    "R2": ("full", "mean", 10), "R3": ("full", "mean", 10),
}
LINEAR = ("Duration", "B0", "B1")
WINDOW = ("RGNN", "DGCNN")


def fit_linear(base, train, variant, seed):
    """Return only numeric arrays. Can reproduce scores without unpickling sklearn."""
    if variant == "Duration":
        lens = base.lengths[train]
        values = np.unique(lens)
        counts = [np.bincount(base.y[train][lens == n], minlength=3) for n in values]
        return dict(length=values, counts=np.stack(counts))
    x = np.stack([base.X[i, :base.lengths[i]].mean(0).ravel() for i in train])
    scaler = StandardScaler().fit(x)
    cls = (LogisticRegression(C=1, max_iter=5000, random_state=seed) if variant == "B0"
           else LinearSVC(C=1, dual=False, max_iter=5000, random_state=seed))
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        cls.fit(scaler.transform(x), base.y[train])
    if cls.classes_.tolist() != [0, 1, 2]:
        raise ValueError("Training split lacks a class")
    return dict(mean=scaler.mean_, scale=scaler.scale_, coef=cls.coef_,
                intercept=cls.intercept_, classes=cls.classes_, n_iter=np.asarray(cls.n_iter_))


def linear_scores(state, base, idx):
    if "counts" in state:
        counts = dict(zip(state["length"], state["counts"]))
        fallback = state["counts"].sum(0)
        x = np.stack([counts.get(n, fallback) for n in base.lengths[idx]])
        return x / x.sum(axis=1, keepdims=True)
    x = np.stack([base.X[i, :base.lengths[i]].mean(0).ravel() for i in idx])
    return ((x - state["mean"]) / state["scale"]) @ state["coef"].T + state["intercept"]


class Windows(Dataset):
    """Sequential eval loader groups by subject/session/trial, never by label."""
    def __init__(self, base, indices):
        self.base = base
        self.lengths = base.lengths[indices]
        self.ids = np.repeat(indices, self.lengths)
        self.offset = np.arange(len(self.ids)) - np.repeat(
            np.cumsum(self.lengths)-self.lengths, self.lengths)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        k = self.ids[i]
        return torch.from_numpy(self.base.X[k, self.offset[i]]), int(self.base.y[k]), True


def libeer_files(root, name):
    root = Path(root)
    files = (["models/RGNN_official.py", "data_utils/constants/seed.py",
              "data_utils/constants/channel_location.py", "data_utils/preprocess.py"]
             if name == "RGNN" else ["models/DGCNN.py", "config/model_param/DGCNN.yaml"])
    return {f: sha256(root / f) for f in files}


class LibEER(nn.Module):
    """Use upstream architectures directly. The upstream split/trainer is never run."""
    def __init__(self, root, name):
        super().__init__()
        root = Path(root).resolve()
        self.rgnn = name == "RGNN"
        source = root / ("models/RGNN_official.py" if self.rgnn else "models/DGCNN.py")
        spec = importlib.util.spec_from_file_location("libeer_" + name, source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        sys.path.insert(0, str(root))
        try:
            spec.loader.exec_module(module)
        finally:
            sys.path.pop(0)
        if self.rgnn:
            self.net = module.SymSimGCNNet(62, 5, 3)
            # PyG >=2.5 may generate SGConv.propagate(edge_weight=...) even
            # though LibEER overrides message(x_j, norm). Use the generic
            # dispatcher on this instance only, retaining upstream message().
            import inspect
            from torch_geometric.nn import MessagePassing
            conv = self.net.conv1
            if "norm" not in inspect.signature(conv.propagate).parameters:
                conv.propagate = MessagePassing.propagate.__get__(conv)
            self.penalty = module.SparseL1Regularization(0.01)
            self.register_buffer("edges", self.net.edge_index.clone())
            self.register_buffer("targets", torch.tensor(self.net.noise_label([0, 1, 2])))
        else:
            module.param_path = str(root / "config/model_param/DGCNN.yaml")
            self.net = module.DGCNN(62, 5, 3)
            self.penalty = module.NewSparseL2Regularization(0.01)

    def forward(self, x, **kwargs):
        if self.rgnn:
            from torch_geometric.data import Data
            return self.net(Data(x=x, edge_index=self.edges, y=len(x))), {}
        return self.net(x), {}

    def regularize(self, y):
        if self.rgnn:
            return self.targets[y], self.penalty(self.net.edge_weight)
        return y, self.penalty(self.net)


def network(args, base):
    if args.variant in WINDOW:
        return LibEER(args.libeer, args.variant)
    return BADGFormer(
        n_channels=base.X.shape[2], n_bands=base.X.shape[3], num_classes=3,
        d_model=args.d_model, gcn_hidden=args.gcn_hidden, t_layers=args.t_layers,
        graph_stride=args.graph_stride, dropout=args.dropout, fc_topk=args.fc_topk,
        graph_topk=args.graph_topk, use_graph=not args.no_graph,
        graph_mode=args.graph_mode, band_fusion=args.band_fusion,
    )


def optimizer(args, model):
    if args.variant in WINDOW:
        cls = torch.optim.Adam if args.variant == "RGNN" else torch.optim.AdamW
        return cls(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, eps=1e-4)
    return torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
