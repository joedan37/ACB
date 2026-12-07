#!/usr/bin/env python3
import argparse
import json
import math
import os
import random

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
    if "_utt" in uid:
        return uid.split("_utt", 1)[0]
    return "_".join(uid.split("_")[:2])


def build_groups(rows):
    groups = {}
    for i, (uid, label, text) in enumerate(rows):
        groups.setdefault(dialogue_key(uid), []).append(i)
    return [
        sorted(g, key=lambda i: int(rows[i][0].split("_utt")[1]))
        if "_utt" in rows[g[0]][0]
        else g
        for g in groups.values()
    ]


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


class AdaptiveBudgetContext(nn.Module):
    """Cross-modal context memory with uncertainty/conflict adaptive top-k reads."""

    def __init__(
        self, dims, hidden, classes, min_ratio=0.25, max_ratio=0.85, temperature=0.5
    ):
        from .train_residual import ResidualReadWriteContext

        super().__init__()
        self.base = ResidualReadWriteContext(dims, hidden, classes)
        self.hidden = hidden
        self.hidden_size = hidden
        self.classes = classes
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio
        self.temperature = temperature
        self.selector = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden * 5, hidden), nn.GELU(), nn.Linear(hidden, 1)
                )
                for _ in range(3)
            ]
        )
        self.raw_scale = nn.Parameter(torch.tensor(0.0))

    def selection_scale(self):
        return 0.2 * torch.tanh(self.raw_scale)

    def _core(self, xs, memories):
        zs = [p(x) for x, p in zip(xs, self.base.proj)]
        updated, read_memories, writes, reads, pairs = [], [], [], [], []
        for i, (z, cell, base_gate, memory) in enumerate(
            zip(zs, self.base.mem, self.base.gates, memories)
        ):
            other_z = torch.stack([zs[j] for j in range(3) if j != i]).mean(0)
            other_m = torch.stack([memories[j] for j in range(3) if j != i]).mean(0)
            cross = 0.5 * (other_z + other_m)
            pair = torch.cat(
                [z, memory, cross, z * cross, torch.abs(z - cross)], dim=-1
            )
            base_write = torch.sigmoid(base_gate(torch.cat([z, memory], -1)))
            write = torch.clamp(base_write + self.base.cross_gates[i](pair), 0.02, 0.98)
            candidate = cell(z, memory)
            new_memory = write * candidate + (1.0 - write) * memory
            read = 1.0 + 0.20 * torch.tanh(self.base.read_gates[i](pair))
            read_memory = read * new_memory
            updated.append(new_memory)
            read_memories.append(read_memory)
            writes.append(write)
            reads.append(read)
            pairs.append(pair)
        fusion_weights = torch.softmax(self.base.fusion(torch.cat(zs, dim=-1)), dim=-1)
        full_shared = sum(
            fusion_weights[:, i : i + 1] * read_memories[i] for i in range(3)
        )
        probe = self.base.fuse(torch.cat(zs + [full_shared], dim=-1))
        prob = torch.softmax(probe, dim=-1)
        entropy = (
            -(prob * torch.log(prob.clamp_min(1e-8))).sum(-1) / math.log(self.classes)
        ).clamp(0.0, 1.0)
        pair_conflicts = []
        for i in range(3):
            for j in range(i + 1, 3):
                similarity = F.cosine_similarity(zs[i], zs[j], dim=-1)
                pair_conflicts.append((1.0 - similarity) / 2.0)
        conflict = torch.stack(pair_conflicts, dim=0).mean(0).clamp(0.0, 1.0)
        difficulty = (0.5 * entropy + 0.5 * conflict).detach()
        ratio = self.min_ratio + (self.max_ratio - self.min_ratio) * difficulty
        return (
            zs,
            updated,
            read_memories,
            writes,
            reads,
            pairs,
            fusion_weights,
            full_shared,
            entropy,
            conflict,
            ratio,
        )

    def _select(self, values, scores, ratio):
        n = values.size(0)
        if n == 0:
            return None, 0, 0
        k = max(1, min(n, int(math.ceil(n * float(ratio.item())))))
        top = torch.topk(scores, k=k, dim=0).indices
        hard = torch.zeros_like(scores)
        hard[top] = 1.0
        soft = torch.softmax(scores / self.temperature, dim=0)
        mask = hard + soft - soft.detach()
        weights = mask / mask.sum().clamp_min(1e-6)
        selected = (weights.unsqueeze(-1) * values).sum(0, keepdim=True)
        return selected, k, n

    def step(self, xs, memories, histories, history_scores):
        (
            zs,
            updated,
            read_memories,
            writes,
            reads,
            pairs,
            fusion_weights,
            full_shared,
            entropy,
            conflict,
            ratio,
        ) = self._core(xs, memories)
        selected = []
        chosen_total, history_total = 0, 0
        for i in range(3):
            if histories[i]:
                values = torch.cat(histories[i], dim=0)
                scores = torch.cat(history_scores[i], dim=0).view(-1)
                context, chosen, total = self._select(values, scores, ratio)
                chosen_total += chosen
                history_total += total
            else:
                context = read_memories[i]
            selected.append(context)
        selected_shared = sum(
            fusion_weights[:, i : i + 1] * selected[i] for i in range(3)
        )
        shared = full_shared + self.selection_scale() * (selected_shared - full_shared)
        output = self.base.fuse(torch.cat(zs + [shared], dim=-1))
        for i in range(3):
            histories[i].append(read_memories[i])
            history_scores[i].append(self.selector[i](pairs[i]))
        compression = 0.0 if history_total == 0 else 1.0 - chosen_total / history_total
        return (
            output,
            updated,
            histories,
            history_scores,
            torch.cat(writes, -1),
            torch.cat(reads, -1),
            entropy,
            conflict,
            ratio,
            compression,
            chosen_total,
            history_total,
        )

    def load_old_checkpoint(self, checkpoint):
        state = checkpoint["state_dict"]
        if any(key.startswith("base.") for key in state):
            return self.load_state_dict(state, strict=False)
        translated = {"base." + key: value for key, value in state.items()}
        return self.load_state_dict(translated, strict=False)


def load_features(path, gram, device):
    cache = torch.load(path, map_location="cpu")
    items = []
    with torch.no_grad():
        for start in range(0, len(cache["ids"]), 512):
            sl = slice(start, start + 512)
            t = gram.contra_head_t(cache["text_final"][sl].to(device))
            v = gram.contra_head_v(cache["video_final"][sl].to(device))
            a = gram.contra_head_a(cache["audio"][sl].to(device))
            items += [
                (t[i].float().cpu(), v[i].float().cpu(), a[i].float().cpu())
                for i in range(t.size(0))
            ]
    return cache, items


def evaluate(model, feats, labels, groups, device):
    model.eval()
    outputs, ys, writes, reads, ratios, compressions = [], [], [], [], [], []
    selected_counts, available_counts = [], []
    entropies, conflicts = [], []
    with torch.no_grad():
        for group in groups:
            memories = [
                torch.zeros(1, model.hidden_size, device=device) for _ in range(3)
            ]
            histories, history_scores = [[], [], []], [[], [], []]
            for idx in group:
                xs = [feats[k][idx : idx + 1].to(device) for k in range(3)]
                result = model.step(xs, memories, histories, history_scores)
                (
                    out,
                    memories,
                    histories,
                    history_scores,
                    write,
                    read,
                    entropy,
                    conflict,
                    ratio,
                    compression,
                    chosen_total,
                    history_total,
                ) = result
                outputs.append(out)
                ys.append(labels[idx : idx + 1].to(device))
                writes.append(write)
                reads.append(read)
                ratios.append(ratio)
                compressions.append(compression)
                entropies.append(entropy)
                conflicts.append(conflict)
                selected_counts.append(chosen_total)
                available_counts.append(history_total)
    result = metrics(torch.cat(outputs), torch.cat(ys), len(set(labels.tolist())))
    result["mean_write_gate"] = float(torch.cat(writes).mean())
    result["mean_read_gate"] = float(torch.cat(reads).mean())
    result["mean_adaptive_budget"] = float(torch.cat(ratios).mean())
    result["context_compression_ratio"] = float(np.mean(compressions))
    result["context_retention_ratio"] = 1.0 - result["context_compression_ratio"]
    result["mean_uncertainty"] = float(torch.cat(entropies).mean())
    result["mean_modality_conflict"] = float(torch.cat(conflicts).mean())
    result["selection_scale"] = float(model.selection_scale().detach().cpu())
    n_targets = max(1, len(selected_counts))
    total_selected = float(sum(selected_counts))
    total_available = float(sum(available_counts))
    result["average_available_history_turns"] = total_available / (3 * n_targets)
    result["average_retained_history_turns"] = total_selected / (3 * n_targets)
    result["micro_context_retention_ratio"] = (
        (total_selected / total_available) if total_available else 1.0
    )
    result["micro_context_compression_ratio"] = (
        1.0 - result["micro_context_retention_ratio"]
    )
    result["history_turn_definition"] = (
        "Mean per-modality selected historical state count; not union of selected utterance IDs"
    )
    result["actual_history_buffer_pruned"] = False
    result["actual_history_storage_reduction_ratio"] = 0.0
    result["num_modalities"] = 3
    result["hidden_size"] = int(model.hidden_size)
    result["bytes_per_value"] = 4
    result["full_vector_bytes_per_target"] = (
        result["average_available_history_turns"] * 3 * model.hidden_size * 4
    )
    result["selected_vector_bytes_per_target"] = (
        result["average_retained_history_turns"] * 3 * model.hidden_size * 4
    )
    result["vector_payload_reduction_ratio"] = (
        (
            1.0
            - result["selected_vector_bytes_per_target"]
            / result["full_vector_bytes_per_target"]
        )
        if result["full_vector_bytes_per_target"]
        else 0.0
    )
    result["storage_measurement_scope"] = (
        "selected-context tensor payload (theoretical; recurrent history remains fully materialized in this implementation)"
    )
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
    ap.add_argument("--min-ratio", type=float, default=0.25)
    ap.add_argument("--max-ratio", type=float, default=0.85)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--lambda-scale", type=float, default=0.005)
    ap.add_argument("--target-scale", type=float, default=0.10)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from .features import load_pretrained_model

    gram = load_pretrained_model(args.pretrain_dir, device, drop_audio_encoder=True)
    for p in gram.parameters():
        p.requires_grad = False
    train, train_items = load_features(args.cache, gram, device)
    test, test_items = load_features(args.test_cache, gram, device)
    feats = [torch.stack([x[k] for x in train_items]) for k in range(3)]
    test_feats = [torch.stack([x[k] for x in test_items]) for k in range(3)]
    labels = sorted(set(train["labels"]))
    label_id = {x: i for i, x in enumerate(labels)}
    y = torch.tensor([label_id[x] for x in train["labels"]])
    ey = torch.tensor([label_id[x] for x in test["labels"]])
    train_groups = build_groups(
        list(zip(train["ids"], train["labels"], train["texts"]))
    )
    test_groups = build_groups(list(zip(test["ids"], test["labels"], test["texts"])))

    model = AdaptiveBudgetContext(
        [z.size(1) for z in feats],
        args.hidden,
        len(labels),
        args.min_ratio,
        args.max_ratio,
        args.temperature,
    ).to(device)
    checkpoint = torch.load(args.init, map_location="cpu")
    missing, unexpected = model.load_old_checkpoint(checkpoint)
    print(
        json.dumps({"init_missing": missing, "init_unexpected": unexpected}), flush=True
    )

    base_params, new_params = [], []
    for name, p in model.named_parameters():
        if name.startswith("base."):
            base_params.append(p)
        else:
            new_params.append(p)
    optimizer = torch.optim.AdamW(
        [
            {"params": base_params, "lr": 2e-5},
            {"params": new_params, "lr": 1e-3},
        ],
        weight_decay=1e-2,
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        random.shuffle(train_groups)
        losses, ratios = [], []
        for group in train_groups:
            memories = [torch.zeros(1, args.hidden, device=device) for _ in range(3)]
            histories, history_scores = [[], [], []], [[], [], []]
            logits, targets, last_ratios = [], [], []
            for idx in group:
                xs = [feats[k][idx : idx + 1].to(device) for k in range(3)]
                result = model.step(xs, memories, histories, history_scores)
                out, memories, histories, history_scores = result[:4]
                logits.append(out)
                targets.append(y[idx : idx + 1].to(device))
                last_ratios.append(result[8])
            logits, targets = torch.cat(logits), torch.cat(targets)
            task = F.cross_entropy(logits, targets)
            scale_loss = args.lambda_scale * (
                model.selection_scale() - args.target_scale
            ).pow(2)
            loss = task + scale_loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(float(loss))
            ratios.extend([float(x.detach()) for x in last_ratios])
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                json.dumps(
                    {
                        "epoch": epoch,
                        "loss": float(np.mean(losses)),
                        "mean_budget": float(np.mean(ratios)),
                        "selection_scale": float(
                            model.selection_scale().detach().cpu()
                        ),
                    }
                ),
                flush=True,
            )

    # Save trained weights BEFORE evaluation so reporting errors cannot lose them.
    checkpoint_path = os.path.join(args.out, "gram_adaptive_budget_context.pt")
    torch.save(
        {
            "model": "gram_adaptive_uncertainty_conflict_budget",
            "state_dict": model.state_dict(),
            "labels": labels,
            "config": vars(args),
            "completed_epochs": args.epochs,
        },
        checkpoint_path + ".tmp",
    )
    os.replace(checkpoint_path + ".tmp", checkpoint_path)
    print("Saved trained checkpoint before evaluation: " + checkpoint_path, flush=True)

    result = evaluate(model, test_feats, ey, test_groups, device)
    payload = {
        "method": "gram_adaptive_uncertainty_conflict_budget",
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
        os.path.join(args.out, "gram_adaptive_budget_context.pt"),
    )
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
