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


class ResidualReadWriteContext(nn.Module):
    """GRAM context gate enhanced with cross-modal residual read/write control."""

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
        self.cross_gates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden * 5, hidden), nn.GELU(), nn.Linear(hidden, 1)
                )
                for _ in dims
            ]
        )
        self.read_gates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden * 5, hidden), nn.GELU(), nn.Linear(hidden, 1)
                )
                for _ in dims
            ]
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, 3),
        )
        self.fuse = nn.Sequential(
            nn.Linear(hidden * 4, hidden * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden * 2, classes),
        )
        # Zero initialization makes the new path an exact residual over the
        # already validated modality-specific gate at the start of fine-tuning.
        for module in list(self.cross_gates) + list(self.read_gates):
            nn.init.zeros_(module[-1].weight)
            nn.init.zeros_(module[-1].bias)
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def _cross(self, zs, memories, index):
        other_z = torch.stack([zs[j] for j in range(3) if j != index], dim=0).mean(0)
        other_m = torch.stack(
            [memories[j] for j in range(3) if j != index], dim=0
        ).mean(0)
        return 0.5 * (other_z + other_m)

    def step(self, xs, memories):
        zs = [p(x) for x, p in zip(xs, self.proj)]
        updated, read_memories, writes, reads = [], [], [], []
        for i, (z, cell, base_gate, memory) in enumerate(
            zip(zs, self.mem, self.gates, memories)
        ):
            cross = self._cross(zs, memories, i)
            pair = torch.cat(
                [z, memory, cross, z * cross, torch.abs(z - cross)], dim=-1
            )
            base_write = torch.sigmoid(base_gate(torch.cat([z, memory], -1)))
            # Cross-modal residual write correction; zero at initialization.
            write = torch.clamp(base_write + self.cross_gates[i](pair), 0.02, 0.98)
            candidate = cell(z, memory)
            new_memory = write * candidate + (1.0 - write) * memory
            # A separate read gate suppresses stale context at prediction time.
            read = 1.0 + 0.20 * torch.tanh(self.read_gates[i](pair))
            read_memory = read * new_memory
            updated.append(new_memory)
            read_memories.append(read_memory)
            writes.append(write)
            reads.append(read)

        fusion_logits = self.fusion(torch.cat(zs, dim=-1))
        weights = torch.softmax(fusion_logits, dim=-1)
        shared = sum(weights[:, i : i + 1] * read_memories[i] for i in range(3))
        output = self.fuse(torch.cat(zs + [shared], dim=-1))
        return output, updated, torch.cat(writes, -1), torch.cat(reads, -1), weights

    def regularization(self, writes, reads, weights):
        # Keep the new controller close to the validated gate initially while
        # allowing it to learn selective, reliable context reads.
        residual = (reads - 1.0).pow(2).mean()
        reliability = (weights * torch.log(weights.clamp_min(1e-8))).sum(1).mean()
        return residual, reliability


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
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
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


def evaluate(model, feats, labels, groups, device):
    model.eval()
    outputs, ys, writes, reads, weights = [], [], [], [], []
    with torch.no_grad():
        for group in groups:
            memories = [
                torch.zeros(1, model.mem[0].hidden_size, device=device)
                for _ in range(3)
            ]
            for idx in group:
                xs = [feats[k][idx : idx + 1].to(device) for k in range(3)]
                out, memories, write, read, weight = model.step(xs, memories)
                outputs.append(out)
                ys.append(labels[idx : idx + 1].to(device))
                writes.append(write)
                reads.append(read)
                weights.append(weight)
    result = metrics(torch.cat(outputs), torch.cat(ys), len(set(labels.tolist())))
    result["mean_write_gate"] = float(torch.cat(writes).mean())
    result["mean_read_gate"] = float(torch.cat(reads).mean())
    result["write_gate_by_modality"] = [
        float(torch.cat(writes)[:, i].mean()) for i in range(3)
    ]
    result["read_gate_by_modality"] = [
        float(torch.cat(reads)[:, i].mean()) for i in range(3)
    ]
    result["fusion_weight_by_modality"] = [
        float(torch.cat(weights)[:, i].mean()) for i in range(3)
    ]
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--test-cache", required=True)
    ap.add_argument("--pretrain-dir", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lambda-read", type=float, default=0.02)
    ap.add_argument("--lambda-fusion", type=float, default=0.002)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from .features import load_pretrained_model

    gram = load_pretrained_model(args.pretrain_dir, device, drop_audio_encoder=True)
    for p in gram.parameters():
        p.requires_grad = False

    from .train_iemocap import load_features

    train, tr_items = load_features(args.cache, gram, device)
    test, te_items = load_features(args.test_cache, gram, device)
    feats = [torch.stack([x[k] for x in tr_items]) for k in range(3)]
    test_feats = [torch.stack([x[k] for x in te_items]) for k in range(3)]
    labels = sorted(set(train["labels"]))
    lid = {x: i for i, x in enumerate(labels)}
    y = torch.tensor([lid[x] for x in train["labels"]])
    ey = torch.tensor([lid[x] for x in test["labels"]])
    tr_groups = build_groups(list(zip(train["ids"], train["labels"], train["texts"])))
    te_groups = build_groups(list(zip(test["ids"], test["labels"], test["texts"])))

    model = ResidualReadWriteContext(
        [z.size(1) for z in feats], args.hidden, len(labels)
    ).to(device)
    checkpoint = torch.load(args.init, map_location="cpu")
    missing, unexpected = model.load_state_dict(checkpoint["state_dict"], strict=False)
    print(
        json.dumps({"init_missing": missing, "init_unexpected": unexpected}), flush=True
    )

    base_names = ("proj", "mem", "gates", "fuse")
    base_params, new_params = [], []
    for name, p in model.named_parameters():
        (base_params if name.startswith(base_names) else new_params).append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": base_params, "lr": 1e-4},
            {"params": new_params, "lr": 1e-3},
        ],
        weight_decay=1e-2,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(tr_groups)
        losses = []
        for group in tr_groups:
            memories = [torch.zeros(1, args.hidden, device=device) for _ in range(3)]
            logits, targets, writes, reads, weights = [], [], [], [], []
            for idx in group:
                xs = [feats[k][idx : idx + 1].to(device) for k in range(3)]
                out, memories, write, read, weight = model.step(xs, memories)
                logits.append(out)
                targets.append(y[idx : idx + 1].to(device))
                writes.append(write)
                reads.append(read)
                weights.append(weight)
            logits, targets = torch.cat(logits), torch.cat(targets)
            writes, reads, weights = (
                torch.cat(writes),
                torch.cat(reads),
                torch.cat(weights),
            )
            task = F.cross_entropy(logits, targets)
            read_reg, fusion_reg = model.regularization(writes, reads, weights)
            loss = task + args.lambda_read * read_reg + args.lambda_fusion * fusion_reg
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(float(loss))
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                json.dumps({"epoch": epoch, "loss": float(np.mean(losses))}), flush=True
            )

    result = evaluate(model, test_feats, ey, te_groups, device)
    payload = {
        "method": "gram_cross_modal_residual_read_write",
        "metrics": result,
        "config": vars(args),
        "counts": {"train": len(y), "test": len(ey)},
        "labels": labels,
    }
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(payload, f, indent=2)
    torch.save(
        {
            "model": payload["method"],
            "state_dict": model.state_dict(),
            "labels": labels,
            "config": vars(args),
        },
        os.path.join(args.out, "gram_cross_modal_residual_read_write.pt"),
    )
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
