# ECERC on IEMOCAP and MELD

The Evidence-Cause Attention Network uses emotion and semantic text features along with audio and visual features. ACB reads the text, audio and visual streams and adds its output to ECERC with a learned scale. The ECERC classifier and ACB branch both train from random initialization. [ECERC paper](https://aclanthology.org/2025.acl-long.102/) · [Upstream repository](https://github.com/TAN-OpenLab/ECERC)

## Prepare the implementation and features

From the repository root, obtain the upstream implementation at the revision used in these experiments.

```sh
git clone https://github.com/TAN-OpenLab/ECERC.git third_party/ECERC
git -C third_party/ECERC checkout 339fcaa68262f3fc64d860ebe6c6f79696e25818
```

Obtain the [ECERC preprocessed features](https://drive.google.com/drive/folders/1DGoPEBvMgMOge7u20wjKn6slYe4awyQi) for the desired dataset under the applicable access terms. Use this layout.

```text
data/raw/ecerc/
  iemocap/
    IEMOCAP_features.pkl
    iemocap_emotion_features_roberta.pkl
    iemocap_emotion_semantic_features_roberta.pkl
  meld/
    meld_emotion_semantic_features_roberta.pkl
```

```sh
python -m backbones.ecerc.prepare --dataset IEMOCAP
python -m backbones.ecerc.prepare --dataset MELD
```

Each command checks the upstream source hashes, generates CPU-compatible model files in `data/ecerc/upstream/` and writes a feature cache to `data/ecerc/iemocap.pt` or `data/ecerc/meld.pt`. Use `--source-dir`, `--features` and `--data-dir` to change the checkout, raw feature root and output data root. With an existing compatible cache, `--code-only` prepares just the required model code. The upstream loader supplies the feature and label order. For MELD, the original backbone receives the upstream visual/audio concatenation and slices it according to its original dimensions. The ACB branch receives the actual text, audio and visual tensors.

## Train

```sh
python -m backbones.ecerc.train --dataset IEMOCAP --data-dir data --out runs/ecerc-iemocap --device cuda
python -m backbones.ecerc.train --dataset MELD --data-dir data --out runs/ecerc-meld --device cuda
```

| Setting | IEMOCAP | MELD |
| --- | --- | --- |
| Seed | 2007 | 0 |
| Adam learning rate | 0.0001 | 0.00001 |
| Dialogue batch size | 64 | 32 |
| Epoch limit / patience | 200 / 50 | 40 / 20 |
| Validation split | First 10% of released training dialogue order | Released validation split |
| Class weighting | Inverse frequency | Uniform |

Both settings use weight decay 0.0002. The highest validation weighted F1 rounded to two decimal places determines `best.pt`. Training stops early once both the validation-loss and weighted-F1 patience counters expire. The script reloads the selected checkpoint, evaluates the held-out split and writes `result.json`. Supply an empty output directory. To run a small training-path check, add `--smoke` and choose a separate output directory.

## Test the pretrained weights

Find `acb-ecerc-iemocap.pt` or `acb-ecerc-meld.pt` in the paper’s supplementary material. Place the file in `checkpoints/` and run the matching command.

```sh
python evaluate.py --experiment ecerc-iemocap --data-dir data --weights-dir checkpoints --device cpu
python evaluate.py --experiment ecerc-meld --data-dir data --weights-dir checkpoints --device cpu
```

| Dataset | Test utterances | Accuracy (%) | Weighted F1 (%) |
| --- | ---: | ---: | ---: |
| IEMOCAP | 1,623 | 71.47 | 71.73 |
| MELD | 2,610 | 67.16 | 66.06 |

Each row describes one pretrained checkpoint. The two evaluations use the ECERC feature splits, which can differ from other backbones on the same named dataset.
