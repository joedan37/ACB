# Adaptive Context Budgeting (ACB)

Adaptive Context Budgeting chooses how many earlier dialogue states to read for each utterance and which states to read for text, vision and audio. This repository contains training and held-out evaluation code for the five ACB settings in the main emotion-recognition experiment.

## Models and reported results

Accuracy and support-weighted F1 are percentages on the test split. Each row represents one training seed. Use the corresponding feature preparation recipe for each backbone, even when two rows use the same dataset.

| Experiment | Seed | Test utterances | Accuracy | Weighted F1 | Checkpoint asset |
| --- | ---: | ---: | ---: | ---: | --- |
| GRAM · IEMOCAP | 42 | 1,622 | 57.95 | 58.01 | `acb-gram-iemocap.pt` |
| GRAM · MELD | 42 | 2,610 | 62.68 | 61.00 | `acb-gram-meld.pt` |
| CMN · IEMOCAP | 42 | 1,623 | 60.20 | 60.30 | `acb-cmn-iemocap.pt` |
| ECERC · IEMOCAP | 2007 | 1,623 | 71.47 | 71.73 | `acb-ecerc-iemocap.pt` |
| ECERC · MELD | 0 | 2,610 | 67.16 | 66.06 | `acb-ecerc-meld.pt` |

We reran all five released checkpoints on CPU with the original held-out features. The [verification reports](verification.json) give the unrounded scores, sample counts, history-selection statistics and checkpoint hashes for these runs.

### Get a checkpoint

Use the asset for the experiment you want to run from **Releases → v1.0.0 → Assets**, or put the identically named file from the supplementary model download in `checkpoints/`. The [model manifest](checkpoints.json) records a SHA-256 digest for each file. From a clone on GitHub, the following command downloads one model from the release associated with that clone.

```bash
mkdir -p checkpoints
gh release download v1.0.0 --pattern acb-cmn-iemocap.pt --dir checkpoints
```

## Environment

Use Python 3.10. The experiment environment used PyTorch 1.12.1. For a CPU evaluation environment on Linux, start with the following commands. For raw feature extraction or GPU training, follow the backbone guide for the matching CUDA build and additional dependencies.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==1.12.1+cpu --extra-index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## Prepare data and train

Obtain the appropriate data release under its original access terms. The backbone guides list the input filenames, preparation commands, training commands and checkpoint selection rules.

| Backbone | Data and training instructions | Checkpoint selection |
| --- | --- | --- |
| GRAM | [Feature extraction and training](gram/README.md) | IEMOCAP uses the final epoch of the third stage. MELD uses the best validation weighted F1. |
| CMN | [IEMOCAP features and training](backbones/cmn/README.md) | Best validation weighted F1 with a seeded dialogue-level holdout. |
| ECERC | [IEMOCAP and MELD features and training](backbones/ecerc/README.md) | Best validation weighted F1 on the dataset-specific validation split. |

Public dataset information is available from [USC IEMOCAP](https://sail.usc.edu/iemocap/) and [MELD](https://affective-meld.github.io/). The evaluation inputs below are the outputs of the preparation steps.

```text
data/
  gram/iemocap/test.pt
  gram/meld/test.pt
  cmn/iemocap.pt
  ecerc/iemocap.pt
  ecerc/meld.pt
checkpoints/
  acb-<backbone>-<dataset>.pt
```

On GRAM–IEMOCAP, ACB starts from a gated-memory stage followed by a cross-modal stage. This setting uses more training than the single-stage GRAM baseline. The ACB branch retains historical vectors in its buffer. The paper's selected-history payload measures the size of the vectors read for a target utterance. GPU memory consumption and end-to-end latency require separate measurements.

## Evaluate a released checkpoint

After preparing the CMN features and obtaining its checkpoint, run this from the repository root:

```bash
python evaluate.py --experiment cmn-iemocap --data-dir data --weights-dir checkpoints --device cpu
```

For GRAM, also pass the official five-modality GRAM bundle. It supplies the frozen projection heads used to transform the cached utterance features. The upstream release contains `log/` and `ckpt/`. [GRAM model zoo](https://github.com/ispamm/GRAM#model-zoo)

```bash
python evaluate.py --experiment gram-iemocap --data-dir data --weights-dir checkpoints \
  --gram-pretrained pretrained_models/GRAM_pretrained_5modalities --device cpu
```

Use `gram-meld` for the MELD checkpoint. For `ecerc-iemocap` and `ecerc-meld`, prepare the pinned ECERC code as described in its guide. Each run verifies the checkpoint digest, predicts test labels and computes metrics from those predictions. It also compares the mean available history, mean selected history and overall selection ratio with the original run. A successful run exits with status 0. It requires the correct test count, both scores within 0.005 percentage points of the table, and each history statistic within 0.0001 of its stored reference. Use `--output` to save the measured and reference values together.

With all five assets and feature sets in place, run this in Bash to check every row and save one JSON report per experiment:

```bash
set -e
for exp in gram-iemocap gram-meld cmn-iemocap ecerc-iemocap ecerc-meld; do
  python evaluate.py --experiment "$exp" --data-dir data --weights-dir checkpoints \
    --gram-pretrained pretrained_models/GRAM_pretrained_5modalities \
    --device cpu --output "results/$exp.json"
done
```

## Third-party software

The experiments build on GRAM, CMN and ECERC. Their upstream implementations and data sources are identified in the backbone guides. GRAM's original [license](licenses/GRAM-MIT.txt) and [third-party notices](licenses/GRAM-THIRD-PARTY.md) are included.
