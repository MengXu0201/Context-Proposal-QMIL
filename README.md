# Context Proposal-QMIL

Context Proposal-QMIL is a video-level multiple-instance learning method.

1. **Sampling and encoding.** Each video is sampled into six temporal segments of three frames. Each frame is encoded by an ImageNet-22k-pretrained ConvNeXt-Tiny, and the frame features of each segment are averaged into a segment token.
2. **Quality scoring.** One shared quality scorer is used by both of the following branches.
3. **Singleton branch.** Segment tokens are aggregated with Entmax-1.5.
4. **Contextual branch.**
   - Proposals are windows of consecutive segments, of length 2 to *L*.
   - Each proposal is described by:
     - the mean of its segment tokens;
     - the feature change between its first and last segment, modulated by a learnable order gate;
     - a length embedding.
   - The top-*k* proposals are aggregated with a temperature softmax.
5. **Fusion.** A utility gate adds the contextual feature to the singleton feature as a residual.
6. **Training loss.** The fused task loss is combined with:
   - branch supervision;
   - utility-gate supervision;
   - a risk-control term;
   - proposal-overlap regularization;
   - an auxiliary frame-level loss.

The same code handles two kinds of task:

- binary classification (BUV, WHBUS);
- ejection-fraction (EF) regression (EchoNet-Dynamic).

Datasets, experimental splits, trained checkpoints and precomputed experimental results are **not** distributed with this repository. The code alone does not reproduce the exact numbers reported in the paper.

## Installation

The code was developed with Python 3.10.

```bash
pip install -r requirements.txt
```

Install a `torch`/`torchvision` build that matches your CUDA version if needed. On first use, `timm` downloads the pretrained `convnext_tiny.fb_in22k` weights.

## Data format

You provide all data. Record files are either:

- CSV with a header row, or
- JSON containing a list of objects.

| Dataset | `--data-root` contents | Required record fields |
|---|---|---|
| `buv`, `whbus` | One folder per video, `<data-root>/<video_id>/`. Frames are `.png`/`.jpg`/`.jpeg` files; sorted file names give the temporal order. | `video_id`, `label` (0 = benign, 1 = malignant) |
| `echonet` | One video per file, `<data-root>/<video_id>.avi` | `video_id`, `ef` (percent), `number_of_frames` |

**Partition rules.**

- Training and validation records must not share videos.
- Test records must not include any training or validation video.
- For BUV, a source group must not appear in more than one of the training, validation and test partitions.

**BUV manifest.** BUV additionally requires `--manifest`, a CSV or JSON file with one row per video and these fields:

- `video_id`
- `final_primary_label`: `benign`, `malignant` or `unresolved`
- `include_primary`: `true` or `false`
- `source_group_id`

Split records are checked against the manifest:

- Only videos with `include_primary` set to `true` and a benign or malignant label are accepted.
- Each record's `label` must match the manifest.
- An optional `source_group_id` in a record must also match the manifest.

**EchoNet-Dynamic EF normalization.** EF targets are standardized using the mean and population standard deviation of the training records. These statistics are stored in the checkpoint and reused for evaluation.

## Training

```bash
python train.py --dataset buv --config configs/buv.yaml \
    --data-root /path/to/buv_frames \
    --train-records /path/to/train.csv --val-records /path/to/val.csv \
    --manifest /path/to/buv_manifest.csv \
    --seed 43 --output-dir runs/buv_seed43
```

**Other datasets.** For WHBUS or EchoNet-Dynamic, use `configs/whbus.yaml` or `configs/echonet.yaml` and omit `--manifest`.

**Shared settings.** `configs/base.yaml` holds:

- frame sampling;
- batch size;
- epoch limit;
- early-stopping patience;
- the auxiliary frame-loss weight;
- the seeds (43–47).

**Checkpoint selection.** The checkpoint with the best validation result is saved as `best.pth`: highest AUC for classification, lowest EF MAE for regression.

## Evaluation

```bash
python evaluate.py --dataset buv --checkpoint runs/buv_seed43/best.pth \
    --data-root /path/to/buv_frames --test-records /path/to/test.csv \
    --manifest /path/to/buv_manifest.csv --output-dir runs/buv_seed43/test
```

Evaluation writes `test_predictions.csv` and `test_metrics.json` to the output directory.

**Classification metrics:**

- ROC AUC
- average precision (AP)
- accuracy, sensitivity and specificity at a probability threshold of 0.5 (malignant is the positive class)
- balanced accuracy

**Regression metrics:**

- EF MAE and RMSE
- R²
- Pearson and Spearman correlation
- AUC and AP for detecting low EF (≤ 50%)
