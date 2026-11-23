# 2.5D U-Net for bone-cavity segmentation

A 2D U-Net (nnU-Net template) that takes the top k slices of a multiphoton z-stack as
input channels and predicts a binary cavity mask for the top slice. Built to
*2.5D U-Net Build Specification* (Nov 22, 2026). Design choices are explained in each
module's docstring.

## Before the first run: open items in `contract.py`

| Item | Where | How to find it |
| --- | --- | --- |
| Raw TIFF axis order | `RAW_AXIS_ORDER` | `python prepare_slices.py --inspect` |
| Specimen of each stack | `SPECIMEN_OF` | lab records (animal or bone per stack) |
| Locked test set | `TEST_CASES` | team decision; whole specimens only |
| Voxel spacing | TIFF metadata | `--inspect` prints it; `SPACING_OVERRIDE_UM` only if missing |

Scripts that need an unset item stop with an `OpenItemError` naming it.

## Run order

Run every command from inside `unet25d/`, not the repository root. The root holds the
older 2D pipeline, whose `contract.py`, `infer.py` and other modules share names with
the ones here.

```bash
cd unet25d
export UNET_DATA_ROOT=/path/to/data      # holds raw/ and raw_labels/
python prepare_slices.py                 # 1. raw/ -> imagesTr/, labelsTr/
python plan.py                           # 2. -> plan.json (commit it)
python verify.py --plan plan.json        # 3. pre-training checks
python train.py --plan plan.json --fold 0 --k 5    # 4. one fold; or: K=5 sbatch train.sbatch
python evaluate.py --plan plan.json --k 5 --split val   # 5. CV score, post-processing decision
python evaluate.py --plan plan.json --k 5 --split test --save-masks  #    once, at the end
python dye_threshold.py --inspect        # 6. per-dye intensity percentiles inside the cavity
python dye_threshold.py --thresholds T0 T1 --roi-dir eval/k5/test/masks --out eval/dye_test
python -m pytest                         # unit tests
```

`raw_labels/volNNN.tif` is an (H, W) mask of the surface slice, nonzero = cavity.

### Step 6: dye thresholding

A thresholding step, not part of the network: on the surface slice, a pixel is dye in
channel d if its raw intensity is strictly above `T_d` and it lies inside the cavity
mask. Channels are independent, so a pixel can be dye in both.

- Choose thresholds with `--inspect`, which prints intensity percentiles inside the
  cavity for each dye and image. Thresholds are raw intensities, in dye channel order.
- The cavity ROI is the true labels (`labelsTr/`) by default, or the U-Net's predicted
  masks with `--roi-dir` (from `evaluate.py --save-masks`).
- Output in `--out` (default `eval/dye/`): `masks/volNNN.tif`, (C, H, W) uint8 with
  1 = dye, and `dye_summary.csv`, which lists cavity pixels, dye pixels and dye fraction
  of the cavity per image and dye, plus the threshold used.

## Layout

| File | Role |
| --- | --- |
| `contract.py` | fixed parameters, shapes, axis order, open items |
| `data.py`, `fingerprint.py`, `unet2d.py`, `losses.py`, `infer.py`, `metrics.py`, `dye.py` | team modules (import only `contract.py`) |
| `wiring.py` | the only way scripts reach team modules |
| `prepare_slices.py`, `plan.py`, `verify.py`, `train.py`, `evaluate.py`, `dye_threshold.py`, `train.sbatch` | scripts |
| `tests/` | one pytest file per module |

Outputs (not in Git): `runs/k<k>/fold<N>/` (`log.csv`, `latest.pt`, `best.pt`,
`config.json`) and `eval/k<k>/<val|test>/` (`per_case.csv`, `summary.json`, `masks/`,
`probs/`). Runs are split by k so the k = 1, 3, 5 comparison does not overwrite itself.
