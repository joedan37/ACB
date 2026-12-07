"""Extract the frozen encoder features used by the GRAM ACB experiments."""

import json
import os
import pickle
import random
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


def load_pretrained_model(pretrain_dir, device, drop_audio_encoder=True):
    from easydict import EasyDict

    root = Path(os.environ.get("GRAM_ROOT", "external/GRAM")).resolve()
    if not (root / "model" / "gram.py").is_file():
        raise FileNotFoundError("Set GRAM_ROOT to the upstream GRAM checkout.")
    sys.path.insert(0, str(root))
    pretrain_dir = Path(pretrain_dir).resolve()
    hps_path = os.path.join(pretrain_dir, "log", "hps.json")
    ckpt_path = os.path.join(pretrain_dir, "ckpt", "model_step_249.pt")
    with open(hps_path, encoding="utf-8") as handle:
        hps = json.load(handle)
    cfg = EasyDict(hps["model_cfg"])
    cfg.model_type = "gram"
    cfg.checkpointing = False
    cfg.fp16 = False
    cfg.captioner_mode = False

    cwd = os.getcwd()
    os.chdir(root)
    try:
        from model import model_registry

        model = model_registry[cfg.model_type](cfg)
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        if isinstance(checkpoint, dict) and "model" in checkpoint:
            checkpoint = checkpoint["model"]
        checkpoint = {
            key.replace("module.", ""): value for key, value in checkpoint.items()
        }
        checkpoint = model.modify_checkpoint(checkpoint)
        missing, unexpected = model.load_state_dict(checkpoint, strict=False)
    finally:
        os.chdir(cwd)

    if drop_audio_encoder and hasattr(model, "audio_encoder"):
        model.audio_encoder = None
    print(f"Loaded pretrained model: {ckpt_path}", flush=True)
    print(
        f"Missing keys: {len(missing)}; unexpected keys: {len(unexpected)}", flush=True
    )
    model.to(device)
    model.eval()
    return model


def read_iemocap_items(dataset_dir, split):
    path = os.path.join(dataset_dir, f"{split}.txt")
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            items.append({"id": parts[0], "label": parts[1], "text": parts[2]})
    return items


def load_pickle_tensor(path, key):
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data[key].float()


def prepare_video_tensor(images, num_frames, image_size):
    total_frames = images.size(0)
    if total_frames >= num_frames:
        frame_idx = torch.linspace(0, total_frames - 1, steps=num_frames).long()
        images = images.index_select(0, frame_idx)
    else:
        pad = images[-1:].repeat(num_frames - total_frames, 1, 1, 1)
        images = torch.cat([images, pad], dim=0)

    _, _, height, width = images.shape
    crop = min(height, width)
    top = (height - crop) // 2
    left = (width - crop) // 2
    images = images[:, :, top : top + crop, left : left + crop]
    if crop != image_size:
        images = F.interpolate(
            images, size=(image_size, image_size), mode="bilinear", align_corners=False
        )
    return images


class IemocapTripletDataset(Dataset):
    def __init__(
        self,
        dataset_dir,
        split,
        num_video_frames,
        image_size,
        classes=None,
        max_per_class=None,
        seed=42,
    ):
        self.dataset_dir = dataset_dir
        self.split = split
        self.split_dir = os.path.join(dataset_dir, split)
        self.num_video_frames = num_video_frames
        self.image_size = image_size
        items = read_iemocap_items(dataset_dir, split)
        if classes:
            items = [item for item in items if item["label"] in set(classes)]
        if max_per_class is not None:
            rng = random.Random(seed)
            by_label = defaultdict(list)
            for item in items:
                by_label[item["label"]].append(item)
            trimmed = []
            for label, label_items in by_label.items():
                label_items = list(label_items)
                rng.shuffle(label_items)
                trimmed.extend(label_items[:max_per_class])
            items = sorted(trimmed, key=lambda item: (item["label"], item["id"]))
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item = self.items[index]
        sample_id = item["id"]
        audio_path = os.path.join(self.split_dir, "audio", f"{sample_id}.pkl")
        video_path = os.path.join(self.split_dir, "video", f"{sample_id}.pkl")
        audio = load_pickle_tensor(audio_path, "audio_feature")
        images = load_pickle_tensor(video_path, "images")
        images = prepare_video_tensor(images, self.num_video_frames, self.image_size)
        return {
            "id": sample_id,
            "label": item["label"],
            "text": item["text"],
            "audio": audio,
            "video": images,
        }


def collate_iemocap(batch):
    return {
        "ids": [item["id"] for item in batch],
        "labels": [item["label"] for item in batch],
        "texts": [item["text"] for item in batch],
        "audio": torch.stack([item["audio"] for item in batch], dim=0),
        "video": torch.stack([item["video"] for item in batch], dim=0),
    }


@torch.no_grad()
def pooled_text_outputs(model, texts, device, fp16=True):
    tokens = model.multimodal_encoder.tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=model.max_caption_len,
        return_tensors="pt",
    ).to(device)
    with torch.cuda.amp.autocast(enabled=fp16):
        output = model.multimodal_encoder.bert(
            input_ids=tokens.input_ids,
            attention_mask=tokens.attention_mask,
            output_hidden_states=False,
        )
    pooled = model.pool_text_for_contra(output.last_hidden_state).float()
    return pooled


@torch.no_grad()
def pooled_video_outputs(model, videos, device, fp16=True):
    videos = videos.to(device, non_blocking=True)
    with torch.cuda.amp.autocast(enabled=fp16):
        final_output = model.forward_vision_encoder(videos)
    return model.pool_vision_for_contra(final_output).float()
