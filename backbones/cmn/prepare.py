import argparse
import inspect
import hashlib
import json
import pickle
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch


def read_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f, encoding="latin1")


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def split_dialogues(keys, seed):
    keys = sorted(keys)
    random.Random(seed).shuffle(keys)
    n = max(1, round(len(keys) * 0.1))
    return sorted(keys[n:]), sorted(keys[:n])


def prepare_cmn(p, output):
    _, labels, own_ids, other_ids, own_ranks, other_ranks = read_pickle(
        p / "dataset.pkl"
    )
    text, text_own, text_other = read_pickle(p / "text/IEMOCAP_text_embeddings.pickle")
    audio = read_pickle(p / "audio/IEMOCAP_audio_features.pickle")
    video = read_pickle(p / "video/IEMOCAP_video_features.pickle")
    train_ids, test_ids = [read_pickle(p / n) for n in ["trainID.pkl", "testID.pkl"]]
    ids = train_ids + test_ids
    assert len(ids) == len(set(ids))
    names = ["hap", "sad", "neu", "ang", "exc", "fru"]
    dims = [len(text[ids[0]]), len(audio[ids[0]]), len(video[ids[0]])]
    queries = np.zeros((len(ids), sum(dims)), np.float32)
    history = np.zeros((len(ids), 40, sum(dims)), np.float32)
    masks = np.zeros((len(ids), 2, 40), bool)
    raw_available = []
    for i, uid in enumerate(ids):
        queries[i] = np.concatenate([text[uid], audio[uid], video[uid]])
        ranks = own_ranks[uid] + other_ranks[uid]
        raw_available.append(len(ranks))
        if not ranks:
            continue
        max_rank = max(ranks)
        for side, (hids, hranks, htext) in enumerate(
            [
                (own_ids[uid], own_ranks[uid], text_own[uid]),
                (other_ids[uid], other_ranks[uid], text_other[uid]),
            ]
        ):
            assert len(hids) == len(hranks) == len(htext)
            for j, (hid, rank) in enumerate(zip(hids, hranks)):
                assert hid != uid
                assert hid.rsplit("_", 1)[0] == uid.rsplit("_", 1)[0]
                slot = 39 - (max_rank - rank)
                if slot < 0:
                    continue
                assert not masks[i, :, slot].any()
                history[i, slot] = np.concatenate([htext[j], audio[hid], video[hid]])
                masks[i, side, slot] = True
    assert np.isfinite(queries).all() and np.isfinite(history).all()
    data = dict(
        query=torch.from_numpy(queries),
        history=torch.from_numpy(history),
        masks=torch.from_numpy(masks),
        ids=ids,
        dims=dims,
        labels=names,
        y=torch.tensor([names.index(labels[i]) for i in ids]),
        train_ids=train_ids,
        test_ids=test_ids,
        raw_available=torch.tensor(raw_available),
        feature_sha256={
            str(file.relative_to(p)): digest(file)
            for file in sorted(p.rglob("*.p*"))
            if file.is_file()
        },
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, output)
    print(
        json.dumps(
            {
                "prepared": "CMN",
                "train": len(train_ids),
                "test": len(test_ids),
                "dims_TAV": dims,
                "labels": Counter(labels[i] for i in ids),
            }
        ),
        flush=True,
    )


def load_cmn(data_dir, seed):
    options = (
        {"weights_only": True}
        if "weights_only" in inspect.signature(torch.load).parameters
        else {}
    )
    d = torch.load(Path(data_dir) / "cmn/iemocap.pt", map_location="cpu", **options)
    train_dialogues = {i.rsplit("_", 1)[0] for i in d["train_ids"]}
    train_keys, dev_keys = split_dialogues(train_dialogues, seed)
    split = {}
    for name, keys in [("train", train_keys), ("dev", dev_keys)]:
        keys = set(keys)
        split[name] = [
            j for j, uid in enumerate(d["ids"]) if uid.rsplit("_", 1)[0] in keys
        ]
    test = set(d["test_ids"])
    split["test"] = [j for j, uid in enumerate(d["ids"]) if uid in test]
    assert not (set(train_keys) | set(dev_keys)) & {i.rsplit("_", 1)[0] for i in test}
    return d, split


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare the six-class CMN IEMOCAP cache."
    )
    parser.add_argument(
        "--features",
        type=Path,
        required=True,
        help="Extracted directory containing dataset.pkl",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    prepare_cmn(args.features, args.data_dir / "cmn/iemocap.pt")
