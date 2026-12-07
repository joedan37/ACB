"""Materialize author model/loader compatibility copies and exact feature caches."""

import argparse
import hashlib
import json
import re
import types
from pathlib import Path
import torch
from .train import DEFAULTS, COMMIT

SOURCE_HASHES = {
    "IEMOCAP/model.py": "34bea04b16a5bcabe97d9b136871152eecdb352f9791e632b1c6d0fdaeb7b7f6",
    "IEMOCAP/dataloader.py": "b249e58c22213245e02f4fd04fb647984b32899ad9fd9f8c5d33e7be190ae605",
    "IEMOCAP/loss.py": "3a7afe62a853ae12fcebc6b69b5a9de5240cd70a47d1cf9d15493364982f7e1e",
    "MELD/model.py": "a09dbe3aa6fd662237fb9833a0544887e9441e46a08783ca39b363d97d6ccc32",
    "MELD/dataloader.py": "121db840ea1d57c2814edb061909fcb9c31f9df944f73e1be42b5e6f8c1387ad",
    "MELD/loss.py": "c348375c27c366e11f2509de30dd0c5c0f224adcf0eb434bc0d0d9fa12045246",
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_source(directory, relative):
    path = directory / relative
    code = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(code).hexdigest() != SOURCE_HASHES[relative]:
        raise ValueError(f"{path} differs from the required ECERC revision {COMMIT}.")
    return code.decode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=list(DEFAULTS), required=True)
    parser.add_argument("--source-dir", type=Path, default=Path("third_party/ECERC"))
    parser.add_argument("--features", type=Path, default=Path("data/raw/ecerc"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--code-only",
        action="store_true",
        help="Prepare model code for existing caches.",
    )
    args = parser.parse_args()
    dataset = args.dataset
    out = args.data_dir / "ecerc"
    upstream = out / "upstream"
    upstream.mkdir(parents=True, exist_ok=True)
    code = read_source(args.source_dir, dataset + "/model.py")
    anchor = "            imask, smask, cmask, mask = identity_mask.cuda(), smask.cuda(), cmask.cuda(), (submask & padmask).cuda()"
    if code.count(anchor) != 1:
        raise ValueError("Expected attention mask definition was not found.")
    code = code.replace(
        anchor,
        anchor
        + "\n        else:\n            imask, mask = identity_mask, submask & padmask",
    )
    (upstream / (dataset.lower() + "_model.py")).write_text(code, encoding="utf-8")
    (upstream / "author_loss.py").write_text(
        read_source(args.source_dir, "IEMOCAP/loss.py"), encoding="utf-8"
    )
    if args.code_only:
        return
    source_features = args.features.resolve()
    loader = read_source(args.source_dir, dataset + "/dataloader.py")
    # Bypass the unused pandas collator. The author's dataset supplies every input tensor.
    loader = loader.replace("import pickle, pandas as pd", "import pickle")
    loader = re.sub(
        r"""(['"])\.\./data/([^'"]+)\1""",
        lambda m: repr(str(source_features / m[2])),
        loader,
    )
    mod = types.ModuleType("feature_loader")
    exec(
        compile(loader, str(args.source_dir / dataset / "dataloader.py"), "exec"),
        mod.__dict__,
    )
    if dataset == "IEMOCAP":
        obj = mod.IEMOCAPRobertaDataset(train=True)
        keys = list(obj.keys)
        cut = int(0.1 * len(keys))
        split_ids = dict(train=keys[cut:], valid=keys[:cut], test=list(obj.testVid))
    else:
        obj = mod.MELDRobertaDataset("train")
        split_ids = dict(
            train=list(obj.train_ids),
            valid=list(obj.valid_ids),
            test=list(obj.test_ids),
        )
    assert not (set(split_ids["train"]) & set(split_ids["valid"]))
    assert not (
        (set(split_ids["train"]) | set(split_ids["valid"])) & set(split_ids["test"])
    )
    splits = {}
    for split, keys in split_ids.items():
        obj.keys = keys
        obj.len = len(keys)
        rows = [obj[i] for i in range(len(obj))]
        for row in rows:
            n = len(row[6])
            assert 0 < n <= 200
            assert all(len(x) == n for x in row[:7])
            expected_dims = (
                [1024, 342, 300] if dataset == "MELD" else DEFAULTS[dataset]["dims"]
            )
            assert [row[i].shape[-1] for i in (0, 2, 3)] == expected_dims, [
                x.shape for x in row[:7]
            ]
            assert row[1].shape[-1] == 1024
            assert all(torch.isfinite(x).all() for x in row[:7])
            assert row[4].shape[-1] == DEFAULTS[dataset]["speakers"]
            assert row[6].min() >= 0 and row[6].max() < len(DEFAULTS[dataset]["names"])
        splits[split] = rows
    metadata = dict(
        source="https://github.com/TAN-OpenLab/ECERC",
        feature_sha256={
            p.name: sha(p)
            for p in sorted((source_features / dataset.lower()).glob("*.pkl"))
        },
        split_ids={s: [str(k) for k in ks] for s, ks in split_ids.items()},
        counts={
            s: dict(
                dialogues=len(rs),
                utterances=sum(len(r[6]) for r in rs),
                max_length=max(len(r[6]) for r in rs),
            )
            for s, rs in splits.items()
        },
        dimensions=DEFAULTS[dataset]["dims"],
        semantic_dimension=1024,
        author_loader_dimensions=expected_dims,
        modality_order_note=(
            "Author MELD loader returns T,V(342),A(300); driver concatenates unchanged but model slices as T,A(300),V(342). Preserved in both backbones for literal author-code baseline; new branch receives actual T,A,V. This upstream inconsistency can affect reproduction."
            if dataset == "MELD"
            else "Author T,A,V order"
        ),
        loader_policy="Exact author loader tensors/order; only absolute file paths changed; no normalization",
    )
    torch.save(dict(splits=splits, metadata=metadata), out / (dataset.lower() + ".pt"))
    (out / (dataset.lower() + "_metadata.json")).write_text(
        json.dumps(metadata, indent=2)
    )
    print(dataset, metadata["counts"], metadata["feature_sha256"], flush=True)


if __name__ == "__main__":
    main()
