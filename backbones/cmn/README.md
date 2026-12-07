# CMN on IEMOCAP

This experiment uses the released six-class Conversational Memory Network features. The PyTorch port follows the released reset-before GRU operations and own/other history masks. The ACB branch adds an emotion-logit correction to the CMN predictor. The original CMN paper used a different four-class protocol. [CMN paper](https://aclanthology.org/N18-1193/) · [Upstream implementation](https://github.com/declare-lab/conv-emotion/tree/master/CMN)

## Prepare the features

Obtain the [released CMN feature archive](https://drive.google.com/file/d/1zWCN2oMdibFkOkgwMG2m02uZmSmynw8c/view) under the applicable IEMOCAP access conditions. From the repository root, extract it with the following layout.

```text
data/raw/cmn/data/
  dataset.pkl
  trainID.pkl
  testID.pkl
  text/IEMOCAP_text_embeddings.pickle
  audio/IEMOCAP_audio_features.pickle
  video/IEMOCAP_video_features.pickle
```

```sh
python -m backbones.cmn.prepare --features data/raw/cmn/data --data-dir data
```

The command writes `data/cmn/iemocap.pt`. It preserves target-specific text-history vectors and constructs the latest 40 history positions from the released speaker-specific ranks. Text, audio and video contribute 100, 100 and 512 features per position. The released training pool contains 5,810 targets and the Session 5 test split has 1,623. For seed 42, a seeded shuffle holds out 10% of the training dialogues for validation.

## Train and test

```sh
python -m backbones.cmn.train --data-dir data --out runs/cmn-iemocap --device cuda
```

The run uses Adam at 0.001 for 10 epochs, logical batches of 512 and microbatches of 64. It selects `best.pt` by validation weighted F1, then evaluates the held-out test split and writes `results.json`. Supply an empty output directory. For a small forward and backward check, use `--smoke` and a separate output directory.

To evaluate the CMN checkpoint from the paper’s supplementary material, place `acb-cmn-iemocap.pt` in `checkpoints/` and run the following.

```sh
python evaluate.py --experiment cmn-iemocap --data-dir data --weights-dir checkpoints --device cpu
```

The single-seed reference is 60.20% test accuracy and 60.30% weighted F1.
