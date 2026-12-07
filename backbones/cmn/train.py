"""Train CMN with adaptive context budgeting on IEMOCAP."""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix

from .prepare import load_cmn
from .model import OfficialCMN
from ..context import BatchedContext


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


class Experiment(nn.Module):
    def __init__(self, dims, classes):
        super().__init__()
        self.dims = dims
        self.backbone = OfficialCMN(sum(dims), classes)
        self.context = BatchedContext(dims, 256, classes)
        self.context_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, data, indices, device):
        q = data["query"][indices].to(device)
        h = data["history"][indices].to(device)
        m = data["masks"][indices].to(device)
        output = self.backbone(q, h, m[:, 0], m[:, 1])
        seq = torch.cat([h, q[:, None]], 1).transpose(0, 1)
        valid = torch.cat(
            [m.any(1), torch.ones(len(indices), 1, dtype=torch.bool, device=device)], 1
        ).T
        aux, stats = self.context(list(seq.split(self.dims, -1)), valid, last_only=True)
        output = output + self.context_scale * aux[0]
        stats = stats[0]
        return (
            output,
            data["y"][indices].to(device),
            stats,
            [data["ids"][i] for i in indices],
        )


def regularization(model):
    l2 = torch.stack(
        [
            p.square().sum() / 2
            for n, p in model.backbone.named_parameters()
            if "bias" not in n
        ]
    ).mean()
    return 0.001 * l2 + 0.005 * (model.context.selection_scale() - 0.1).square()


def evaluate(model, data, keys, device, batch_size):
    model.eval()
    predictions, targets, stats, ids = [], [], [], []
    start = time.time()
    with torch.no_grad():
        for offset in range(0, len(keys), batch_size):
            out, y, st, uids = model(data, keys[offset : offset + batch_size], device)
            assert torch.isfinite(out).all()
            predictions.append(out.cpu())
            targets.append(y.cpu())
            stats.append(st.cpu())
            ids += uids
    output, target, st = torch.cat(predictions), torch.cat(targets), torch.cat(stats)
    assert len(ids) == len(set(ids)) == len(target)
    pred = output.argmax(-1)
    classes = list(range(len(data["labels"])))
    met = dict(
        accuracy=float(accuracy_score(target, pred)),
        weighted_f1=float(f1_score(target, pred, average="weighted", zero_division=0)),
        macro_f1=float(
            f1_score(target, pred, labels=classes, average="macro", zero_division=0)
        ),
        unweighted_accuracy=float(
            recall_score(target, pred, labels=classes, average="macro", zero_division=0)
        ),
        per_class_f1=f1_score(
            target, pred, labels=classes, average=None, zero_division=0
        ).tolist(),
        confusion_matrix=confusion_matrix(target, pred, labels=classes).tolist(),
        cross_entropy=float(F.cross_entropy(output, target)),
        utterances=len(ids),
        seconds=time.time() - start,
        average_available_history_turns=float(st[:, 0].mean()),
        average_retained_history_turns=float(st[:, 1].mean()),
    )
    if model.context is not None:
        ratio = float(st[:, 1].sum() / st[:, 0].sum().clamp_min(1))
        met.update(
            micro_context_retention_ratio=ratio,
            mean_adaptive_budget=float(st[:, 2].mean()),
            mean_uncertainty=float(st[:, 3].mean()),
            mean_conflict=float(st[:, 4].mean()),
            full_vector_bytes_per_target=float(st[:, 0].mean()) * 3 * 256 * 4,
            selected_vector_bytes_per_target=float(st[:, 1].mean()) * 3 * 256 * 4,
            vector_payload_reduction_ratio=1 - ratio,
            actual_history_storage_reduction_ratio=0.0,
            context_scale=float(model.context_scale.detach()),
            selected_memory_mixing_scale=float(
                model.context.selection_scale().detach()
            ),
            compression_scope="Auxiliary-branch selected vector payload only; full history remains stored; native backbone is not pruned.",
        )
    return met, dict(ids=ids, labels=target, predictions=pred, logits=output)


def evaluate_checkpoint(dataset, checkpoint_dict, data_dir, device):
    if dataset.upper() != "IEMOCAP":
        raise ValueError("The released CMN setting is IEMOCAP.")
    data, splits = load_cmn(data_dir, 42)
    model = Experiment(data["dims"], len(data["labels"])).to(device)
    model.load_state_dict(checkpoint_dict["state_dict"], strict=True)
    metrics, _ = evaluate(model, data, splits["test"], device, 64)
    return {
        "accuracy": metrics["accuracy"],
        "weighted_f1": metrics["weighted_f1"],
        "n_test": metrics["utterances"],
        "average_available_history_turns": metrics["average_available_history_turns"],
        "average_retained_history_turns": metrics["average_retained_history_turns"],
        "micro_context_retention_ratio": metrics["micro_context_retention_ratio"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs/cmn-iemocap"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Quick training-path check on a subset."
    )
    args = parser.parse_args()
    outdir = args.out
    outdir.mkdir(parents=True, exist_ok=True)
    if any(outdir.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {outdir}")
    device = torch.device(args.device)
    torch.set_num_threads(4)
    seed_all(args.seed)
    data, splits = load_cmn(args.data_dir, args.seed)
    model = Experiment(data["dims"], len(data["labels"])).to(device)
    epochs = 1 if args.smoke else 10
    if args.smoke:
        splits = {s: k[:2] for s, k in splits.items()}
    batch_size, micro_size = 512, 64
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0)
    config = dict(
        seed=args.seed,
        epochs=epochs,
        logical_batch_size=512,
        micro_batch_size=64,
        learning_rate=0.001,
        dataset="IEMOCAP",
        method="CMN + ACB",
    )
    (outdir / "config.json").write_text(json.dumps(config, indent=2))
    seed_all(args.seed + 1000)  # paired training dropout starts from same seed
    order_rng = random.Random(args.seed)
    best, best_epoch = -1.0, 0
    start_run = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(splits["train"])
        order_rng.shuffle(order)
        losses = []
        start = time.time()
        for offset in range(0, len(order), batch_size):
            keys = order[offset : offset + batch_size]
            optimizer.zero_grad(set_to_none=True)
            batch_loss = 0.0
            for j in range(0, len(keys), micro_size):
                micro = keys[j : j + micro_size]
                output, y, _, _ = model(data, micro, device)
                loss = F.cross_entropy(output, y) + regularization(model)
                assert torch.isfinite(loss), "Nonfinite training loss"
                weight = len(micro) / len(keys)
                (loss * weight).backward()
                batch_loss += float(loss.detach()) * weight
            assert all(
                v.grad is None or torch.isfinite(v.grad).all()
                for v in model.parameters()
            ), "Nonfinite gradient"
            for v in model.parameters():
                if v.grad is not None:
                    nn.utils.clip_grad_norm_([v], 40.0)
            optimizer.step()
            losses.append(batch_loss)
        dev, _ = evaluate(model, data, splits["dev"], device, micro_size)
        row = dict(
            epoch=epoch,
            train_loss=float(np.mean(losses)),
            dev=dev,
            seconds=time.time() - start,
        )
        print(json.dumps(row), flush=True)
        if not args.smoke:
            with open(outdir / "history.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")
        if dev["weighted_f1"] > best:
            best, best_epoch = dev["weighted_f1"], epoch
            if not args.smoke:
                torch.save(
                    dict(state_dict=model.state_dict(), epoch=epoch),
                    outdir / "best.tmp",
                )
                (outdir / "best.tmp").replace(outdir / "best.pt")
    if not args.smoke:
        checkpoint = torch.load(outdir / "best.pt", map_location=device)
        model.load_state_dict(checkpoint["state_dict"])
    test, predictions = evaluate(model, data, splits["test"], device, micro_size)
    if args.smoke:
        print("SMOKE_FORWARD_BACKWARD_DEV_TEST_OK", flush=True)
        return
    torch.save(predictions, outdir / "predictions.pt")
    payload = dict(
        metrics=test,
        config=config,
        best_epoch=best_epoch,
        best_dev_weighted_f1=best,
        total_seconds=time.time() - start_run,
        peak_allocated_gpu_bytes=torch.cuda.max_memory_allocated(),
    )
    (outdir / "results.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
