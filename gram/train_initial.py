#!/usr/bin/env python3
import argparse
import json
import os
import random
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def dialogue_key(uid):
    return "_".join(uid.split("_")[:2])


def build_groups(rows):
    groups = defaultdict(list)
    for i, (uid, label, text) in enumerate(rows):
        groups[dialogue_key(uid)].append(i)
    return list(groups.values())


class Baseline(nn.Module):
    def __init__(self, d, classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, classes),
        )

    def forward(self, x):
        return self.net(x)


class AutoContext(nn.Module):
    def __init__(self, dims, hidden, classes):
        super().__init__()
        self.proj = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(d, hidden), nn.LayerNorm(hidden), nn.GELU())
                for d in dims
            ]
        )
        self.mem = nn.ModuleList([nn.GRUCell(hidden, hidden) for _ in dims])
        self.gates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden * 2, hidden), nn.GELU(), nn.Linear(hidden, 1)
                )
                for _ in dims
            ]
        )
        self.fuse = nn.Sequential(
            nn.Linear(hidden * 4, hidden * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden * 2, classes),
        )

    def step(self, xs, memories):
        hs = []
        new = []
        keep = []
        for x, pr, cell, gate, m in zip(xs, self.proj, self.mem, self.gates, memories):
            z = pr(x)
            score = torch.sigmoid(gate(torch.cat([z, m], -1)))
            candidate = cell(z, m)
            nm = score * candidate + (1 - score) * m
            hs.append(z)
            new.append(nm)
            keep.append(score)
        # current multimodal evidence plus managed shared memory
        shared = torch.stack(new, 0).mean(0)
        out = self.fuse(torch.cat(hs + [shared], -1))
        return out, new, torch.cat(keep, -1)


def metrics(logits, labels, ncls):
    pred = logits.argmax(1)
    acc = float((pred == labels).float().mean())
    f1 = []
    for c in range(ncls):
        tp = ((pred == c) & (labels == c)).sum().item()
        fp = ((pred == c) & (labels != c)).sum().item()
        fn = ((pred != c) & (labels == c)).sum().item()
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        f1.append(f)
    counts = torch.bincount(labels, minlength=ncls).float()
    weighted = float(
        (torch.tensor(f1, device=counts.device) * counts / counts.sum()).sum()
    )
    return {
        "accuracy": acc,
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": weighted,
        "per_class_f1": f1,
    }


def evaluate(model, feats, labels, groups, device, auto=False):
    model.eval()
    outs = []
    ys = []
    with torch.no_grad():
        if auto:
            for g in groups:
                mem = [
                    torch.zeros(1, model.mem[0].hidden_size, device=device)
                    for _ in range(3)
                ]
                for idx in g:
                    xs = [feats[k][idx : idx + 1].to(device) for k in range(3)]
                    o, mem, _ = model.step(xs, mem)
                    outs.append(o)
                    ys.append(labels[idx : idx + 1].to(device))
        else:
            x = torch.cat([z.to(device) for z in feats], -1)
            outs = [model(x)]
            ys = [labels.to(device)]
    return metrics(torch.cat(outs), torch.cat(ys), len(set(labels.tolist())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--test-cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pretrain-dir", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--only", choices=["native", "auto", "both"], default="both")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Use GRAM's native pretrained projection heads only. No Gaussian/context extensions are enabled.
    from .features import load_pretrained_model

    model = load_pretrained_model(args.pretrain_dir, device, drop_audio_encoder=True)
    for p in model.parameters():
        p.requires_grad = False
    from .train_iemocap import load_features

    train, tf = load_features(args.cache, model, device)
    test, ef = load_features(args.test_cache, model, device)
    feats = [torch.stack([x[k] for x in tf]) for k in range(3)]
    test_feats = [torch.stack([x[k] for x in ef]) for k in range(3)]
    labels_all = sorted(set(train["labels"]))
    lid = {x: i for i, x in enumerate(labels_all)}
    y = torch.tensor([lid[x] for x in train["labels"]])
    ey = torch.tensor([lid[x] for x in test["labels"]])
    bmet = None
    amet = None
    if args.only in ("native", "both"):
        # Native GRAM baseline classifier on frozen native GRAM embeddings.
        base = Baseline(sum(z.size(1) for z in feats), len(labels_all)).to(device)
        opt = torch.optim.AdamW(base.parameters(), lr=2e-3, weight_decay=1e-2)
        for ep in range(1, args.epochs + 1):
            base.train()
            order = torch.randperm(len(y))
            losses = []
            for ix in order.split(args.batch_size):
                x = torch.cat([z[ix].to(device) for z in feats], -1)
                yy = y[ix].to(device)
                loss = F.cross_entropy(base(x), yy)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(float(loss))
        bmet = evaluate(
            base,
            test_feats,
            ey,
            build_groups(
                [
                    (u, l, t)
                    for u, l, t in zip(test["ids"], test["labels"], test["texts"])
                ]
            ),
            device,
            False,
        )
    if args.only in ("auto", "both"):
        # Autonomous multimodal context manager.
        auto = AutoContext([z.size(1) for z in feats], 256, len(labels_all)).to(device)
        opt = torch.optim.AdamW(auto.parameters(), lr=2e-3, weight_decay=1e-2)
        groups = build_groups(
            [
                (u, l, t)
                for u, l, t in zip(train["ids"], train["labels"], train["texts"])
            ]
        )
        for ep in range(1, args.epochs + 1):
            auto.train()
            random.shuffle(groups)
            losses = []
            for g in groups:
                mem = [torch.zeros(1, 256, device=device) for _ in range(3)]
                logits = []
                yy = []
                for idx in g:
                    xs = [feats[k][idx : idx + 1].to(device) for k in range(3)]
                    o, mem, _ = auto.step(xs, mem)
                    logits.append(o)
                    yy.append(y[idx : idx + 1].to(device))
                loss = F.cross_entropy(torch.cat(logits), torch.cat(yy))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(auto.parameters(), 2.0)
                opt.step()
                losses.append(float(loss))
        amet = evaluate(
            auto,
            test_feats,
            ey,
            build_groups(
                [
                    (u, l, t)
                    for u, l, t in zip(test["ids"], test["labels"], test["texts"])
                ]
            ),
            device,
            True,
        )
    result = {
        "labels": labels_all,
        "metrics": bmet
        if args.only == "native"
        else amet
        if args.only == "auto"
        else {"native_gram": bmet, "gram_auto_multimodal_context": amet},
        "model": args.only,
        "config": vars(args),
        "counts": {"train": len(y), "test": len(ey)},
    }
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(result, f, indent=2)
    if args.only in ("native", "both"):
        torch.save(
            {
                "model": "native_gram_classifier",
                "state_dict": base.state_dict(),
                "labels": labels_all,
            },
            os.path.join(args.out, "native_gram.pt"),
        )
    if args.only in ("auto", "both"):
        torch.save(
            {
                "model": "gram_auto_multimodal_context",
                "state_dict": auto.state_dict(),
                "labels": labels_all,
            },
            os.path.join(args.out, "gram_auto_context.pt"),
        )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
