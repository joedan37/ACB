# GRAM with Adaptive Context Budgeting

Run the commands below in Bash from the repository root. The IEMOCAP and MELD runs use separate ACB implementations and checkpoints. IEMOCAP uses a three-stage initialization and the final training epoch. MELD uses smooth gates and selects the checkpoint with the highest development-set weighted F1.

## Frozen feature encoder

Clone [upstream GRAM](https://github.com/ispamm/GRAM) and obtain its five-modality pretrained model and the three encoder assets listed in its [installation instructions and model zoo](https://github.com/ispamm/GRAM#download-basic-encoders-pretrained-checkpoints). Set the paths for this shell:

```bash
git clone https://github.com/ispamm/GRAM.git external/GRAM
git -C external/GRAM checkout --detach b70c5c213de7d5bbd5f453e22757583c8d0ad599
export GRAM_ROOT="$PWD/external/GRAM"
export GRAM_CKPT="$PWD/pretrained_models/GRAM_pretrained_5modalities"
```

```text
external/GRAM/pretrained_weights/
  beats/BEATs_iter3_plus_AS2M.pt
  bert/bert-base-uncased/                 # model, tokenizer and configuration
  clip/EVA01_CLIP_g_14_psz14_s11B.pt
pretrained_models/GRAM_pretrained_5modalities/
  ckpt/model_step_249.pt
  log/hps.json
```

For feature extraction, use the dependencies in the upstream `preinstall.sh` plus `imageio-ffmpeg` for MELD. The experiment environment used Python 3.10, PyTorch 1.12.1+cu113, torchvision 0.13.1+cu113, torchaudio 0.12.1+cu113, transformers 4.31.0, NumPy 1.26.4, librosa 0.9.2, OpenCV 4.7.0.72 and imageio-ffmpeg 0.6.0. Use matching PyTorch, torchvision and torchaudio builds. The upstream install script pins a different PyTorch stack. Use a CUDA GPU for feature extraction with the original mixed-precision settings.

## IEMOCAP

Use the six-class processed [IEMOCAP representation](https://huggingface.co/datasets/Berzerker/IEMOCAP/tree/6e95313098ae12357c248f6966fcf890300324fa) under the applicable [IEMOCAP access terms](https://sail.usc.edu/iemocap/). Preserve the order of its split files. Each tab-separated line contains an utterance ID, a label and the transcript. The audio pickle contains `audio_feature` and the video pickle contains `images`.

```text
data/raw/iemocap/
  train.txt
  test.txt
  train/{audio,video}/<utterance_id>.pkl
  test/{audio,video}/<utterance_id>.pkl
```

```bash
python -m gram.prepare_iemocap --dataset-dir data/raw/iemocap \
  --pretrain-dir "$GRAM_CKPT" --cache-dir data/gram/iemocap
```

The cached splits contain 5,747 training utterances and 1,622 test utterances. The cache uses two 224 × 224 video frames and FP16 encoder inference. To prepare only the held-out split for checkpoint evaluation, append `--split test`.

Run the three stages in order. Each stage starts with seed 42 and trains for 20 epochs. In the first stage the `--only auto` option selects the initialization used by the published ACB run.

```bash
COMMON=(--cache data/gram/iemocap/train.pt --test-cache data/gram/iemocap/test.pt
        --pretrain-dir "$GRAM_CKPT" --epochs 20 --seed 42)
python -m gram.train_initial "${COMMON[@]}" --only auto --out runs/gram-iemocap/stage1
python -m gram.train_residual "${COMMON[@]}" \
  --init runs/gram-iemocap/stage1/gram_auto_context.pt --out runs/gram-iemocap/stage2
python -m gram.train_iemocap "${COMMON[@]}" \
  --init runs/gram-iemocap/stage2/gram_cross_modal_residual_read_write.pt \
  --out runs/gram-iemocap/acb
```

The final checkpoint is `runs/gram-iemocap/acb/gram_adaptive_budget_context.pt`. The label order is `ang, exc, fru, hap, neu, sad`.

## MELD

Obtain the original MELD clips and split annotations from [MELD](https://affective-meld.github.io/). Place each split's extracted media under its own directory; file lookup also accepts nested directories within the split.

```text
data/raw/meld/
  train_sent_emo.csv
  dev_sent_emo.csv
  test_sent_emo.csv
  extracted/train/dia<dialogue_id>_utt<utterance_id>.mp4
  extracted/dev/dia<dialogue_id>_utt<utterance_id>.mp4
  extracted/test/dia<dialogue_id>_utt<utterance_id>.mp4
```

```bash
python -m gram.prepare_meld --raw data/raw/meld --pretrain-dir "$GRAM_CKPT" \
  --out data/gram/meld --batch 16
python -m gram.train_meld --mode adaptive --cache data/gram/meld \
  --pretrain-dir "$GRAM_CKPT" --out runs/gram-meld/acb --epochs 40 --patience 8 \
  --batch-utterances 256 --lr 0.0003 --gate-lr 0.0001 --seed 42
```

The extraction script reports missing and undecodable videos in per-split audit files. The original run encoded 9,988 train, 1,108 development and 2,610 test utterances. Use `--split test` to prepare only the test cache. The cache directory is resumable; start a fresh one when changing the raw input or encoder configuration.

Training groups whole dialogues into batches of roughly 256 utterances and computes an utterance-weighted loss. It evaluates the held-out test split after restoring the best development checkpoint. The reference run selected epoch 5 and stopped after epoch 13. The checkpoint is `runs/gram-meld/acb/best.pt`. The label order is `anger, disgust, fear, joy, neutral, sadness, surprise`.

Use the GRAM checkpoint for your dataset from the paper’s supplementary material. The [repository README](../README.md) gives the filename and evaluation command.
