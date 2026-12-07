"""Rerun held-out inference and compare the released ACB checkpoints to the paper."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import torch


def sha256(path):
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_weights(path):
    options = {"map_location": "cpu"}
    if "weights_only" in inspect.signature(torch.load).parameters:
        options["weights_only"] = True
    return torch.load(path, **options)


def load_gram_heads(path, device):
    """Read the three frozen, bias-free projection matrices from upstream GRAM."""
    if path.is_dir():
        path = path / "ckpt" / "model_step_249.pt"
    state = load_weights(path)
    state = state.get("model", state)
    heads = torch.nn.Module()
    for name in ("contra_head_t", "contra_head_v", "contra_head_a"):
        key = name + ".linear.weight"
        matrix = state[key] if key in state else state["module." + key]
        out_dim, in_dim = matrix.shape
        projection = torch.nn.Linear(in_dim, out_dim, bias=False)
        projection.weight = torch.nn.Parameter(matrix.float().detach(), requires_grad=False)
        setattr(heads, name, projection)
    return heads.to(device).eval()


def evaluate_gram(dataset, checkpoint, data_dir, device, pretrained):
    from gram.train_iemocap import AdaptiveBudgetContext, build_groups, evaluate, load_features

    heads = load_gram_heads(pretrained, device)
    cache_path = data_dir / "gram" / dataset / "test.pt"
    label_map = {label: i for i, label in enumerate(checkpoint["labels"])}
    if dataset == "iemocap":
        cache, items = load_features(cache_path, heads, device)
        feats = [torch.stack([row[k] for row in items]) for k in range(3)]
        labels = torch.tensor([label_map[x] for x in cache["labels"]])
        groups = build_groups(list(zip(cache["ids"], cache["labels"], cache["texts"])))
        model = AdaptiveBudgetContext([x.shape[1] for x in feats], 256, len(label_map)).to(device)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        metrics = evaluate(model, feats, labels, groups, device)
        count = len(labels)
    else:
        from gram.train_meld import SmoothAdaptiveBudgetContext, data_from_cache
        from gram.train_meld import evaluate as evaluate_meld

        data = data_from_cache(cache_path, heads, device, label_map)
        dims = [x.shape[1] for x in data[1]]
        model = SmoothAdaptiveBudgetContext(dims, 256, len(label_map)).to(device)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        metrics, predictions = evaluate_meld(model, data, device, "adaptive")
        count = len(predictions["labels"])
    return dict(metrics, n_test=count)


def main():
    manifest = json.loads(Path(__file__).with_name("checkpoints.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=tuple(manifest))
    parser.add_argument("--weights-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--gram-pretrained", type=Path, help="GRAM five-modality checkpoint directory or .pt file")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                        choices=("cuda", "cpu"))
    parser.add_argument("--output", type=Path, help="Also write the JSON verification report to this file")
    args = parser.parse_args()
    backbone, dataset = args.experiment.split("-")
    if backbone == "gram" and args.gram_pretrained is None:
        parser.error("GRAM evaluation requires --gram-pretrained")
    expected = manifest[args.experiment]
    checkpoint_path = args.weights_dir / expected["filename"]
    digest = sha256(checkpoint_path)
    if digest != expected["sha256"]:
        raise ValueError(f"Checkpoint SHA-256 mismatch for {checkpoint_path.name}.")
    checkpoint = load_weights(checkpoint_path)
    device = torch.device(args.device)
    if backbone == "gram":
        metrics = evaluate_gram(dataset, checkpoint, args.data_dir, device, args.gram_pretrained)
    elif backbone == "cmn":
        from backbones.cmn.train import evaluate_checkpoint
        metrics = evaluate_checkpoint(dataset, checkpoint, args.data_dir, device)
    else:
        from backbones.ecerc.train import evaluate_checkpoint
        metrics = evaluate_checkpoint(dataset, checkpoint, args.data_dir, device)

    measured = {"accuracy_pct": 100 * metrics["accuracy"],
                "weighted_f1_pct": 100 * metrics["weighted_f1"],
                "n_test": metrics["n_test"]}
    compared = {key: expected[key] for key in measured}
    matches = (measured["n_test"] == compared["n_test"]
               and all(abs(measured[key] - compared[key]) <= 0.005000001
                       for key in ("accuracy_pct", "weighted_f1_pct")))
    selection_reference = expected["history_selection"]
    selection = {key: metrics[key] for key in selection_reference}
    selection_matches = all(abs(selection[key] - target) <= 1e-4
                            for key, target in selection_reference.items())
    report = dict(experiment=args.experiment, device=args.device, checkpoint_sha256=digest,
                  measured=measured, reference=compared, matches_rounded_table=matches,
                  history_selection=selection, history_reference=selection_reference,
                  matches_history_reference=selection_matches)
    rendered = json.dumps(report, indent=2, allow_nan=False)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    return 0 if matches and selection_matches else 1


if __name__ == "__main__":
    raise SystemExit(main())
