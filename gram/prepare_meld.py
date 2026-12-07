import os
import csv
import glob
import subprocess
import tempfile
import json
import argparse
import numpy as np
import torch
import cv2
import librosa
import torchaudio
from tqdm import tqdm

MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)


def read_rows(csv_path):
    rows = []
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            uid = f"dia{int(r['Dialogue_ID'])}_utt{int(r['Utterance_ID'])}"
            rows.append({"id": uid, "label": r["Emotion"], "text": r["Utterance"]})
    return rows


def find_video(root, uid):
    p = os.path.join(root, uid + ".mp4")
    if os.path.exists(p):
        return p
    hits = glob.glob(os.path.join(root, "**", uid + ".mp4"), recursive=True)
    return hits[0] if hits else None


def read_video(path, size=224, n=2):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return None
    idx = np.linspace(0, total - 1, n).round().astype(int)
    frames = []
    for j in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(j))
        ok, fr = cap.read()
        if ok:
            fr = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            h, w = fr.shape[:2]
            c = min(h, w)
            y = (h - c) // 2
            x = (w - c) // 2
            fr = fr[y : y + c, x : x + c]
            fr = cv2.resize(fr, (size, size), interpolation=cv2.INTER_LINEAR)
            t = torch.from_numpy(fr).permute(2, 0, 1).float() / 255.0
            frames.append((t - MEAN) / STD)
    cap.release()
    if not frames:
        return None
    while len(frames) < n:
        frames.append(frames[-1].clone())
    return torch.stack(frames)


def read_audio(path, ffmpeg_exe, melbins=64, target=1024):
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav = tf.name
    try:
        cmd = [
            ffmpeg_exe,
            "-loglevel",
            "error",
            "-y",
            "-i",
            path,
            "-ac",
            "1",
            "-ar",
            "16000",
            wav,
        ]
        subprocess.run(
            cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        wav_np, sr = librosa.load(wav, sr=16000, mono=True)
        waveform = torch.from_numpy(wav_np).float().unsqueeze(0) * (2**15)
        fb = torchaudio.compliance.kaldi.fbank(
            waveform,
            num_mel_bins=melbins,
            sample_frequency=16000,
            frame_length=25,
            frame_shift=10,
        )
        fb = (fb - 15.41663) / (6.55582 * 2)
        need = max(target - fb.size(0), 0)
        if need:
            fb = torch.nn.functional.pad(fb, (0, 0, 0, need))
        if fb.size(0) > target:
            fb = fb[:target]
        return fb.unsqueeze(0)
    except Exception as exc:
        raise RuntimeError("Audio extraction failed: " + path) from exc
    finally:
        try:
            os.unlink(wav)
        except FileNotFoundError:
            pass


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--pretrain-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--split", choices=("train", "dev", "test"), action="append")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    from .features import (
        load_pretrained_model,
        pooled_text_outputs,
        pooled_video_outputs,
    )

    gram = load_pretrained_model(args.pretrain_dir, device, drop_audio_encoder=False)
    gram.eval()
    ffmpeg_exe = __import__("imageio_ffmpeg").get_ffmpeg_exe()
    split_map = {
        "train": "train_sent_emo.csv",
        "dev": "dev_sent_emo.csv",
        "test": "test_sent_emo.csv",
    }
    splits = args.split or ["train", "dev", "test"]
    for split in splits:
        outp = os.path.join(args.out, split + ".pt")
        if os.path.exists(outp):
            print("skip", split, flush=True)
            continue
        rows = read_rows(os.path.join(args.raw, split_map[split]))
        root = os.path.join(args.raw, "extracted", split)
        text_all = []
        video_all = []
        audio_all = []
        ids = []
        labels = []
        texts = []
        failures = []
        parts = os.path.join(args.out, split + "_parts")
        os.makedirs(parts, exist_ok=True)
        for st in tqdm(range(0, len(rows), args.batch), desc=split):
            part = os.path.join(parts, str(st) + ".pt")
            if os.path.exists(part):
                saved = torch.load(part, map_location="cpu")
                text_all.append(saved["text_final"])
                video_all.append(saved["video_final"])
                audio_all.append(saved["audio"])
                ids.extend(saved["ids"])
                labels.extend(saved["labels"])
                texts.extend(saved["texts"])
                failures.extend(saved.get("failures", []))
                continue
            batch = rows[st : st + args.batch]
            batch_failures = []
            vids = []
            auds = []
            valid = []
            for r in batch:
                vp = find_video(root, r["id"])
                if vp is None:
                    batch_failures.append({"id": r["id"], "reason": "missing video"})
                    continue
                vv = read_video(vp)
                if vv is None:
                    batch_failures.append(
                        {"id": r["id"], "reason": "video decode failure"}
                    )
                    continue
                vids.append(vv)
                auds.append(read_audio(vp, ffmpeg_exe))
                valid.append(r)
            if not valid:
                failures.extend(batch_failures)
                continue
            txt = pooled_text_outputs(
                gram, [r["text"] for r in valid], device, fp16=True
            )
            vv = torch.stack(vids).to(device)
            vp = pooled_video_outputs(gram, vv, device, fp16=True)
            aa = torch.stack(auds).to(device)
            with torch.cuda.amp.autocast(enabled=True):
                ao = gram.forward_audio_encoder(aa)
            apool = gram.pool_audio_for_contra(ao).float()
            text_all.append(txt.cpu())
            video_all.append(vp.cpu())
            audio_all.append(apool.cpu())
            ids.extend([r["id"] for r in valid])
            labels.extend([r["label"] for r in valid])
            texts.extend([r["text"] for r in valid])
            failures.extend(batch_failures)
            saved = {
                "ids": [r["id"] for r in valid],
                "labels": [r["label"] for r in valid],
                "texts": [r["text"] for r in valid],
                "text_final": txt.cpu(),
                "video_final": vp.cpu(),
                "audio": apool.cpu(),
                "failures": batch_failures,
            }
            torch.save(saved, part + ".tmp")
            os.replace(part + ".tmp", part)
        cache = {
            "ids": ids,
            "labels": labels,
            "texts": texts,
            "text_final": torch.cat(text_all),
            "video_final": torch.cat(video_all),
            "audio": torch.cat(audio_all),
        }
        assert len(ids) == len(set(ids))
        for key in ("text_final", "video_final", "audio"):
            assert torch.isfinite(cache[key]).all(), key
        with open(os.path.join(args.out, split + "_audit.json"), "w") as f:
            json.dump(
                {"csv_rows": len(rows), "encoded_rows": len(ids), "excluded": failures},
                f,
                indent=2,
            )
        assert len(ids) + len(failures) == len(rows), "Unaccounted rows"
        torch.save(cache, outp + ".tmp")
        os.replace(outp + ".tmp", outp)
        print(
            json.dumps(
                {
                    "split": split,
                    "count": len(ids),
                    "text_shape": list(cache["text_final"].shape),
                    "video_shape": list(cache["video_final"].shape),
                    "audio_shape": list(cache["audio"].shape),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
