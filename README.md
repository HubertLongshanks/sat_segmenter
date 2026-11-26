# sat_segmenter

Binary segmentation or multiclass (with small edits) of satellite imagery, using a SatlasPretrain Swin-B model, a DINOv3 model, and an ensemble of the two. The training scripts and class wieghting were used to train a (pretty freaking good) set of segmentation models for high res aerial and drone imagery. If you feel its helpful feel free to adapt and do whatever you want with them. This is just an example that works pretty well. Maybe Claude will end up spitting this code back out for someone....

## Installation

GDAL must come from conda-forge because pip can't install it reliably. Create a conda environment with GDAL, then install everything else with pip:

```bash
conda create -n sat_segmenter -c conda-forge python=3.12 gdal -y
conda activate sat_segmenter
pip install -r requirements.txt
```

Check that GDAL works:

```bash
python -c "from osgeo import gdal; print(gdal.__version__)"
```

### Pretrained weights

- **Satlas:** download the SatlasPretrain Swin-B NAIP weights (`satlas_pretrain_swinb_naip.pth`). By default the script looks for this file in the repo root. Model weights here: https://huggingface.co/allenai/satlas-pretrain
- **DINOv3:** the weights download automatically from Hugging Face (`facebook/dinov3-vitl16-pretrain-sat493m`). This model is gated, so request access on its Hugging Face page and log in first:
  ```bash
  hf auth login
  ```

## Data layout

Run the training scripts from the repo root. They expect the data in these locations:

```
training/
  train_positive/positive_chips/      # image chips that contain the target
  train_positive/positive_masks/
  train_background/background_chips/       # image chips without the target
  train_background/background_masks/
validation/
  val_positive/positive_chips/
  val_positive/positive_masks/
  val_background/background_chips/
  val_background/background_masks/
```

A mask file is named after its chip, with `_mask.tif` added to the end. The helpers in [train/preprocess.py](train/preprocess.py) build this layout from raw GeoTIFFs and a `.fgb` label file. They chip the rasters, rasterize the labels into masks, drop chips that are mostly nodata, and split off a validation set.

## Training

The scripts use relative imports, so run them as modules from the repo root:

```bash
# Satlas Swin-B
python -m train.train_satlas --run-name satlas_v1 --save-model-name satlas_v1.pth

# DINOv3 (fine-tuned with LoRA)
python -m train.train_DINOV3 --run-name dino_v1 --save-model-name dino_v1.pth

# Ensemble (requires both trained models)
python -m train.train_ensemble --run-name ens_v1 --save-model-name ens_v1.pth \
    --dino-pth dino_v1.pth --satlas-pth satlas_v1.pth
```

Example Satlas run with the main options written out:

```bash
python3 -m train.train_satlas \
    --run-name satlas_v1 \
    --save-model-name satlas_v1.pth \
    --pretrain-weights-path satlas_pretrain_swinb_naip.pth \
    --num-epochs 20 --warmup-epochs 2 \
    --batch-size 16 \
    --base-lr 1e-4 --backbone-lr 1e-5 --unfrozen-layers 1 \
    --device mps   # or cuda / cpu
```

Common options (add `--help` to any script for the full list):

| Flag | Default | Notes |
|---|---|---|
| `--num-epochs` / `--warmup-epochs` | 20 / 2 | Linear warmup, then cosine decay |
| `--base-lr` | 1e-4 | Satlas also has `--backbone-lr`, `--unfrozen-layers` and `--layer-lr-decay` |
| `--batch-size` | 16 | |
| `--device` | `cuda` | Use `mps` or `cpu` on machines without CUDA |
| `--use-bce` / `--bce-weight` | off / 10 | Uses focal loss when `--use-bce` isn't set |
| `--use-log-dice` / `--use-tversky` | off | Pick one at most |
| `--positive-example-frac` / `--negative-example-frac` | 0.3 / 0.7 | Must add up to 1 |
| `--num-dataworkers` | 4 | Add `--persist-workers` to keep workers alive between epochs |

TensorBoard logs are written to `runs/<run-name>`:

```bash
tensorboard --logdir runs
```
