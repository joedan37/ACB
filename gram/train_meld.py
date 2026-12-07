"""MELD repair experiment: matched optimizer steps, smooth gates, dev-only selection."""

import argparse
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .smooth_budget_context import SmoothAdaptiveBudgetContext
from .train_initial import Baseline
from .train_iemocap import build_groups, load_features, metrics, seed_all


def packs(groups, budget, rng):
    order = list(groups)
    rng.shuffle(order)
    result = []
    pack = []
    count = 0
    for group in order:
        pack.append(group)
        count += len(group)
        if count >= budget:
            result.append(pack)
            pack = []
            count = 0
    if pack:
        result.append(pack)
    return result


def dialog(model, feats, group, device, mode):
    if mode == "baseline":
        return model(torch.cat([x[group].to(device) for x in feats], -1)), []
    mem = [torch.zeros(1, model.hidden_size, device=device) for _ in range(3)]
    histories = [[], [], []]
    scores = [[], [], []]
    outputs = []
    stats = []
    for idx in group:
        result = model.step(
            [x[idx : idx + 1].to(device) for x in feats], mem, histories, scores
        )
        output, mem, histories, scores = result[:4]
        outputs.append(output)
        stats.append(result[4:])
    return torch.cat(outputs), stats


@torch.no_grad()
def evaluate(model, data, device, mode):
    model.eval()
    cache, feats, y, groups = data
    outputs = []
    targets = []
    ids = []
    rows = []
    for group in groups:
        logits, stats = dialog(model, feats, group, device, mode)
        outputs.append(logits)
        targets.append(y[group].to(device))
        ids.extend(cache["ids"][i] for i in group)
        rows += stats
    logits = torch.cat(outputs)
    targets = torch.cat(targets)
    met = metrics(logits, targets, logits.size(1))
    met["loss"] = F.cross_entropy(logits, targets).item()
    available = sum(len(g) * (len(g) - 1) / 2 for g in groups) / len(y)
    met["average_available_history_turns"] = available
    if mode == "adaptive":
        write = torch.cat([r[0] for r in rows]).cpu()
        read = torch.cat([r[1] for r in rows]).cpu()
        met.update(
            mean_write_gate=write.mean().item(),
            mean_read_gate=read.mean().item(),
            mean_write_gate_per_modality=write.mean(0).tolist(),
            write_near_lower_fraction=(write < 0.03).float().mean().item(),
            write_near_upper_fraction=(write > 0.97).float().mean().item(),
            read_near_lower_fraction=(read < 0.81).float().mean().item(),
            read_near_upper_fraction=(read > 1.19).float().mean().item(),
            write_quantiles=torch.quantile(
                write.flatten(), torch.tensor([0.0, 0.1, 0.5, 0.9, 1.0])
            ).tolist(),
            mean_uncertainty=torch.cat([r[2] for r in rows]).mean().item(),
            mean_modality_conflict=torch.cat([r[3] for r in rows]).mean().item(),
            mean_adaptive_budget=torch.cat([r[4] for r in rows]).mean().item(),
            selection_scale=model.selection_scale().item(),
        )
        selected = sum(r[6] for r in rows)
        full = sum(r[7] for r in rows)
        met["average_retained_history_turns"] = selected / (3 * len(y))
        met["context_retention_ratio"] = 1 - float(np.mean([r[5] for r in rows]))
        met["context_compression_ratio"] = 1 - met["context_retention_ratio"]
        met["micro_context_retention_ratio"] = selected / full if full else 1.0
        met["micro_context_compression_ratio"] = (
            1 - met["micro_context_retention_ratio"]
        )
        met["full_vector_bytes_per_target"] = full / len(y) * model.hidden_size * 4
        met["selected_vector_bytes_per_target"] = (
            selected / len(y) * model.hidden_size * 4
        )
        met["vector_payload_reduction_ratio"] = met["micro_context_compression_ratio"]
        met["actual_history_storage_reduction_ratio"] = 0.0
        met["storage_measurement_scope"] = (
            "Hypothetical selected-history vector payload; full history still materialized"
        )
        met["history_turn_definition"] = (
            "Mean selected historical recurrent-state count per modality, excluding current utterance"
        )
    else:
        met["average_retained_history_turns"] = 0.0
        met["selected_vector_bytes_per_target"] = 0.0
        met["storage_measurement_scope"] = "No historical memory in baseline"
    return met, {
        "ids": ids,
        "labels": targets.cpu(),
        "logits": logits.cpu(),
        "predictions": logits.argmax(-1).cpu(),
    }


def train_epoch(model, data, optimizer, device, mode, epoch, seed, budget):
    model.train()
    cache, feats, y, groups = data
    batches = packs(groups, budget, random.Random(seed + epoch))
    total_loss = 0.0
    for batch in batches:
        n = sum(map(len, batch))
        optimizer.zero_grad()
        for group in batch:
            logits, stats = dialog(model, feats, group, device, mode)
            ce = F.cross_entropy(logits, y[group].to(device), reduction="sum") / n
            loss = ce
            if mode == "adaptive":
                write = torch.cat([x[0] for x in stats])
                read = torch.cat([x[1] for x in stats])
                gate_reg = 0.001 * (
                    (write - 0.5).square().mean() + (read - 1.0).square().mean()
                )
                scale_reg = 0.005 * (model.selection_scale() - 0.1).square()
                loss = loss + (gate_reg + scale_reg) * len(group) / n
            assert torch.isfinite(loss), "nonfinite training loss"
            loss.backward()
            total_loss += ce.detach().item() * n
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
    return total_loss / len(y), len(batches)


def data_from_cache(path, gram, device, labelmap):
    cache, items = load_features(path, gram, device)
    feats = [torch.stack([item[i] for item in items]) for i in range(3)]
    assert len(cache["ids"]) == len(set(cache["ids"]))
    groups = build_groups(list(zip(cache["ids"], cache["labels"], cache["texts"])))
    y = torch.tensor([labelmap[l] for l in cache["labels"]])
    assert sum(map(len, groups)) == len(y)
    return cache, feats, y, groups


def atomic_save(payload, path):
    tmp = str(path) + ".tmp"
    torch.save(payload, tmp)
    Path(tmp).replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "adaptive"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="data/gram/meld")
    ap.add_argument("--pretrain-dir", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--batch-utterances", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gate-lr", type=float, default=1e-4)
    args = ap.parse_args()
    seed_all(args.seed)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / "best.pt").exists(), (
        "Use a fresh run directory; do not overwrite existing runs"
    )
    from .features import load_pretrained_model

    gram = load_pretrained_model(args.pretrain_dir, device, drop_audio_encoder=True)
    labels = sorted(
        set(torch.load(Path(args.cache) / "train.pt", map_location="cpu")["labels"])
    )
    lid = {l: i for i, l in enumerate(labels)}
    train = data_from_cache(Path(args.cache) / "train.pt", gram, device, lid)
    dev = data_from_cache(Path(args.cache) / "dev.pt", gram, device, lid)
    dims = [x.size(1) for x in train[1]]
    seed_all(args.seed)
    if args.mode == "baseline":
        model = Baseline(sum(dims), len(labels)).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    else:
        model = SmoothAdaptiveBudgetContext(dims, 256, len(labels)).to(device)
        slow = []
        normal = []
        for name, p in model.named_parameters():
            (
                slow
                if any(k in name for k in ["gates", "fusion", "selector", "raw_scale"])
                else normal
            ).append(p)
        optimizer = torch.optim.AdamW(
            [{"params": normal, "lr": args.lr}, {"params": slow, "lr": args.gate_lr}],
            weight_decay=0.01,
        )
    best = -1.0
    stale = 0
    best_epoch = 0
    curves = []
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        train_loss, updates = train_epoch(
            model,
            train,
            optimizer,
            device,
            args.mode,
            epoch,
            args.seed,
            args.batch_utterances,
        )
        val, _ = evaluate(model, dev, device, args.mode)
        improved = val["weighted_f1"] > best + 1e-8
        if improved:
            best = val["weighted_f1"]
            best_epoch = epoch
            stale = 0
            atomic_save(
                {
                    "state_dict": model.state_dict(),
                    "labels": labels,
                    "epoch": epoch,
                    "dev_metrics": val,
                    "config": vars(args),
                    "optimizer": optimizer.state_dict(),
                },
                out / "best.pt",
            )
        else:
            stale += 1
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "optimizer_updates": updates,
            "dev": val,
            "best_epoch": best_epoch,
            "seconds": time.time() - start,
        }
        curves.append(row)
        with (out / "training.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        if stale >= args.patience:
            break
    best_ckpt = torch.load(out / "best.pt", map_location=device)
    model.load_state_dict(best_ckpt["state_dict"], strict=True)
    # Test features/labels are first loaded after validation-based checkpoint selection.
    test = data_from_cache(Path(args.cache) / "test.pt", gram, device, lid)
    test_met, preds = evaluate(model, test, device, args.mode)
    atomic_save(preds, out / "test_predictions.pt")
    result = {
        "dataset": "MELD",
        "variant": args.mode,
        "metrics": test_met,
        "best_epoch": best_epoch,
        "dev_metrics": best_ckpt["dev_metrics"],
        "completed_epochs": len(curves),
        "labels": labels,
        "counts": {"train": len(train[2]), "dev": len(dev[2]), "test": len(test[2])},
        "config": vars(args),
        "protocol": "Matched whole-dialogue packs (~256 utterances/update), utterance-weighted loss, dev weighted-F1 checkpoint selection and patience8; test evaluated only after selection",
        "fixes": [
            "smooth bounded cross-modal write/read gates",
            "reduced learning rates",
            "gate regularization",
            "matched optimizer update frequency",
            "dev-only early stopping",
        ],
        "speaker_note": "Shared per-modality memory retained; no speaker-specific architectural change in this repair",
    }
    (out / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
