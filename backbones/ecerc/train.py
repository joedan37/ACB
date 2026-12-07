"""ECERC official-feature training with an optional adaptive-context residual.

Author architecture and defaults are preserved. No GRAM features or weights.
"""

import argparse
import hashlib
import inspect
import importlib.util
import json
import random
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, RandomSampler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    recall_score,
    classification_report,
    confusion_matrix,
)
from ..context import BatchedContext

HERE = Path(__file__).resolve().parent
COMMIT = "339fcaa68262f3fc64d860ebe6c6f79696e25818"
DEFAULTS = {
    "IEMOCAP": dict(
        seed=2007,
        epochs=200,
        patience=50,
        batch_size=64,
        lr=1e-4,
        dims=[1024, 1582, 342],
        speakers=2,
        names=["hap", "sad", "neu", "ang", "exc", "fru"],
    ),
    "MELD": dict(
        seed=0,
        epochs=40,
        patience=20,
        batch_size=32,
        lr=1e-5,
        dims=[1024, 300, 342],
        speakers=9,
        names=["neu", "sur", "fea", "sad", "joy", "dis", "ang"],
    ),
}


def module(path, name):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run python -m backbones.ecerc.prepare first."
        )
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def state_hash(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def collate(rows):
    # Exact author padding and flattening order: time,batch for features;
    # batch,time for masks/labels; predictions flatten dialogue by dialogue.
    return [
        pad_sequence([r[i] for r in rows], batch_first=(i in (5, 6))) for i in range(7)
    ] + [[r[7] for r in rows]]


def flatten(x, lengths):
    return torch.cat([x[:n, b] for b, n in enumerate(lengths)])


class Experiment(nn.Module):
    def __init__(self, dataset, adaptive, cuda, data_dir):
        super().__init__()
        conf = DEFAULTS[dataset]
        self.dataset = dataset
        arch = module(
            Path(data_dir) / "ecerc/upstream" / (dataset.lower() + "_model.py"),
            dataset + "_model",
        )
        dt, da, dv = conf["dims"]
        self.backbone = arch.ECERC(
            SimpleNamespace(feature_type="multi"),
            d_t=dt,
            d_a=da,
            d_v=dv,
            base_layer=1,
            input_size=dt + da + dv,
            hidden_size=128,
            n_speakers=conf["speakers"],
            n_classes=len(conf["names"]),
            cuda_flag=cuda,
        )
        self.initial_backbone_sha256 = state_hash(self.backbone)
        # Isolate branch initialization RNG so paired backbone training starts
        # from identical parameters and RNG; dropout subsequently differs.
        if adaptive:
            with torch.random.fork_rng(devices=[]):
                self.context = BatchedContext(conf["dims"], 256, len(conf["names"]))
            self.context_scale = nn.Parameter(torch.tensor(0.1))
        else:
            self.context = None

    def forward(self, data):
        text, semantic, audio, visual, speaker, mask, labels = data[:7]
        lengths = mask.sum(1).long().tolist()
        logp = self.backbone(
            torch.cat([text, audio, visual], -1), semantic, speaker, mask, lengths
        )
        stats = None
        if self.context is not None:
            # MELD author loader returns T,V,A, while its training driver names
            # them T,A,V. Preserve author's concatenation for ECERC; feed the
            # new modality-specific branch the true T,A,V tensors.
            features = (
                [text, visual, audio]
                if self.dataset == "MELD"
                else [text, audio, visual]
            )
            residual, stats = self.context(features, mask.T.bool())
            logp = F.log_softmax(
                logp + self.context_scale * flatten(residual, lengths), -1
            )
            stats = flatten(stats, lengths)
        target = torch.cat([labels[b, :n] for b, n in enumerate(lengths)])
        return logp, target, stats


def loss_fn(dataset, device, data_dir):
    alpha = None
    if dataset == "IEMOCAP":
        alpha = 1 / torch.tensor(
            [
                0.087178797,
                0.145836136,
                0.229786089,
                0.148392305,
                0.140051123,
                0.24875555,
            ],
            device=device,
        )
    return module(Path(data_dir) / "ecerc/upstream/author_loss.py", "author_loss").Loss(
        alpha=alpha
    )


def run_epoch(model, loader, criterion, device, optimizer=None, detailed=False):
    model.train(optimizer is not None)
    losses, ys, ps, probs, all_stats, ids, history_counts = [], [], [], [], [], [], []
    start = time.monotonic()
    with torch.set_grad_enabled(optimizer is not None):
        for data in loader:
            data = [x.to(device) for x in data[:7]] + [data[7]]
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            logp, target, stats = model(data)
            loss = criterion(logp, target)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite classification loss")
            if optimizer is not None:
                objective = loss
                if model.context is not None:
                    objective = (
                        objective
                        + 0.005 * (model.context.selection_scale() - 0.1).square()
                    )
                objective.backward()
                optimizer.step()
            losses.append(loss.item())
            ys.append(target.detach().cpu())
            ps.append(logp.detach().argmax(-1).cpu())
            if detailed:
                probs.append(logp.detach().cpu())
                history_counts.extend(
                    [t for n in data[5].sum(1).long().tolist() for t in range(n)]
                )
                ids.extend(
                    [
                        str(vid) + ":" + str(t)
                        for vid, n in zip(data[7], data[5].sum(1).long().tolist())
                        for t in range(n)
                    ]
                )
                if stats is not None:
                    all_stats.append(stats.cpu())
    y = torch.cat(ys).numpy()
    p = torch.cat(ps).numpy()
    result = dict(
        loss=float(np.mean(losses)),
        accuracy=100 * accuracy_score(y, p),
        weighted_f1=100 * f1_score(y, p, average="weighted", zero_division=0),
        macro_f1=100 * f1_score(y, p, average="macro", zero_division=0),
        uar=100 * recall_score(y, p, average="macro", zero_division=0),
        utterances=len(y),
        seconds=time.monotonic() - start,
    )
    artifact = None
    if detailed:
        result["history_reference"] = dict(
            mean_available_history_turns=float(np.mean(history_counts)),
            total_available_history_turns=sum(history_counts),
            definition="Number of preceding utterances in the same dialogue; excludes current utterance.",
        )
        result["confusion_matrix"] = confusion_matrix(y, p).tolist()
        result["per_class"] = classification_report(
            y, p, output_dict=True, zero_division=0
        )
        artifact = dict(
            labels=torch.tensor(y),
            predictions=torch.tensor(p),
            log_probs=torch.cat(probs),
            utterance_ids=ids,
        )
        if all_stats:
            s = torch.cat(all_stats).double()
            artifact["context_stats"] = s
            n, k = s[:, 0], s[:, 1]
            # Payload accounting only: 3 modalities x 256 float32 values.
            unit = 3 * 256 * 4
            result["context"] = dict(
                mean_available_history_turns=n.mean().item(),
                mean_retained_history_turns=k.mean().item(),
                total_available_history_turns=n.sum().item(),
                total_retained_history_turns=k.sum().item(),
                retained_read_fraction=(k.sum() / n.sum().clamp_min(1)).item(),
                mean_full_read_payload_bytes=(n.mean() * unit).item(),
                mean_selected_read_payload_bytes=(k.mean() * unit).item(),
                mean_selected_payload_saving_bytes=((n - k).mean() * unit).item(),
                mean_target_ratio=s[:, 2].mean().item(),
                mean_entropy=s[:, 3].mean().item(),
                mean_conflict=s[:, 4].mean().item(),
                context_scale=model.context_scale.item(),
                selection_scale=model.context.selection_scale().item(),
                physical_history_storage_reduction_bytes=0,
                accounting="Selected read-vector payload only; full history and ECERC context remain resident. Ranking scans full history. No FLOP/speed/storage reduction is asserted.",
            )
    return result, artifact


def load_data(dataset, data_dir):
    cache_file = Path(data_dir) / "ecerc" / (dataset.lower() + ".pt")
    # Locally prepared tensor cache may contain NumPy scalar dialogue IDs.
    options = (
        {"weights_only": False}
        if "weights_only" in inspect.signature(torch.load).parameters
        else {}
    )
    return torch.load(cache_file, map_location="cpu", **options)


def evaluate_checkpoint(dataset, checkpoint_dict, data_dir, device):
    device = torch.device(device)
    dataset = dataset.upper()
    model = Experiment(dataset, True, device.type == "cuda", data_dir).to(device)
    model.load_state_dict(checkpoint_dict["state_dict"], strict=True)
    rows = load_data(dataset, data_dir)["splits"]["test"]
    loader = DataLoader(
        rows, batch_size=DEFAULTS[dataset]["batch_size"], collate_fn=collate
    )
    metrics, _ = run_epoch(
        model, loader, loss_fn(dataset, device, data_dir), device, detailed=True
    )
    return {
        "accuracy": metrics["accuracy"] / 100,
        "weighted_f1": metrics["weighted_f1"] / 100,
        "n_test": metrics["utterances"],
        "average_available_history_turns": metrics["context"][
            "mean_available_history_turns"
        ],
        "average_retained_history_turns": metrics["context"][
            "mean_retained_history_turns"
        ],
        "micro_context_retention_ratio": metrics["context"]["retained_read_fraction"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(DEFAULTS), required=True)
    ap.add_argument("--variant", choices=["baseline", "adaptive"], default="adaptive")
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    conf = DEFAULTS[args.dataset]
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise RuntimeError("Choose an empty output directory")
    device = torch.device(args.device)
    torch.set_num_threads(4)
    seed_all(conf["seed"])
    cache = load_data(args.dataset, args.data_dir)
    rows = cache["splits"]
    if args.smoke:
        rows = {
            s: [tuple([x[: min(4, len(r[6]))] for x in r[:7]] + [r[7]]) for r in rs[:2]]
            for s, rs in rows.items()
        }
    model = Experiment(
        args.dataset, args.variant == "adaptive", device.type == "cuda", args.data_dir
    ).to(device)
    criterion = loss_fn(args.dataset, device, args.data_dir)
    optimizer = torch.optim.Adam(model.parameters(), lr=conf["lr"], weight_decay=0.0002)
    # Dedicated sampler RNG ensures identical dialogue order in paired runs.
    generator = torch.Generator().manual_seed(conf["seed"])
    loaders = {
        s: DataLoader(
            rs,
            batch_size=2 if args.smoke else conf["batch_size"],
            sampler=RandomSampler(rs, generator=generator) if s == "train" else None,
            collate_fn=collate,
            num_workers=0,
        )
        for s, rs in rows.items()
    }
    config = dict(
        dataset=args.dataset,
        variant=args.variant,
        **conf,
        weight_decay=0.0002,
        source_commit=COMMIT,
        initial_backbone_sha256=model.initial_backbone_sha256,
        feature_metadata=cache["metadata"],
        parameter_count=sum(p.numel() for p in model.parameters()),
        device=str(device),
        gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        selection="Validation weighted F1 rounded to 2 decimals, author strict-improvement rule",
        differences_from_author_driver=[
            "Separate RNG for paired train sampling; deterministic validation order",
            "Test evaluated only after selecting best validation checkpoint",
            "CPU-only missing-mask compatibility fix; CUDA architecture unchanged",
        ],
        adaptive_context=dict(
            hidden=256,
            min_ratio=0.25,
            max_ratio=0.85,
            temperature=0.5,
            residual_scale_initial=0.1,
            selection_scale_initial=0,
            regularizer_weight=0.005,
            frozen_features=True,
            backbone_trainable=True,
            pretrained_checkpoint=None,
        ),
        code_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in HERE.glob("*.py")
        },
        smoke=args.smoke,
    )
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config), flush=True)
    best_f = -1
    best_l = float("inf")
    bad_f = bad_l = 0
    start = time.monotonic()
    for epoch in range(1, (2 if args.smoke else conf["epochs"]) + 1):
        train, _ = run_epoch(model, loaders["train"], criterion, device, optimizer)
        val, _ = run_epoch(model, loaders["valid"], criterion, device)
        record = dict(epoch=epoch, train=train, valid=val)
        print(json.dumps(record), flush=True)
        with (args.out / "history.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        score = round(val["weighted_f1"], 2)
        vloss = round(val["loss"], 4)
        if score > best_f:
            best_f = score
            bad_f = 0
            torch.save(
                dict(
                    state_dict=model.state_dict(),
                    epoch=epoch,
                    valid={k: float(v) for k, v in val.items()},
                ),
                args.out / "best.pt",
            )
        else:
            bad_f += 1
        if vloss < best_l:
            best_l = vloss
            bad_l = 0
        else:
            bad_l += 1
        if bad_f >= conf["patience"] and bad_l >= conf["patience"]:
            break
    checkpoint = torch.load(args.out / "best.pt", map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    test, artifact = run_epoch(model, loaders["test"], criterion, device, detailed=True)
    test.update(
        best_epoch=checkpoint["epoch"],
        best_valid=checkpoint["valid"],
        epochs_completed=epoch,
        total_seconds=time.monotonic() - start,
        parameter_count=config["parameter_count"],
        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated()
        if device.type == "cuda"
        else 0,
        gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved()
        if device.type == "cuda"
        else 0,
        checkpoint_file_bytes=(args.out / "best.pt").stat().st_size,
        parameter_storage_bytes=sum(
            p.numel() * p.element_size() for p in model.parameters()
        ),
        dataset=args.dataset,
        variant=args.variant,
        seed=conf["seed"],
        smoke=args.smoke,
    )
    torch.save(artifact, args.out / "test_predictions.pt")
    (args.out / "result.json").write_text(json.dumps(test, indent=2))
    print("FINAL " + json.dumps(test), flush=True)


if __name__ == "__main__":
    main()
