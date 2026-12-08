# 2.5D U-Net for bone-cavity segmentation

A 2D U-Net (nnU-Net template) that takes the top k slices of a multiphoton z-stack as
input channels and predicts a binary cavity mask for the top slice. A thresholding step
then marks dye pixels inside the cavity. Built to *2.5D U-Net Build Specification*
(Nov 22, 2026). Design choices are explained in each module's docstring.

## Our data (as of 2026-12-07)

12 stacks from 7 bones: `BC05_D0`, `BC05_D2`, `BC06_D0`, `BC06_D2`, `BC07_D0`, `BC07_D2`,
`BC08_D0`, `BC08_D2`, `BC12_D0`, `BC12_D2`, `BC13_D0`, `BC14_D0` (bone `BC##`, imaging day
`D0`/`D2`/`D4`). Delivered in `/projects/HaaseLab/capstone/capstone_data/dataset/`.
BC05–BC07 were added on 2026-12-07 from the lab folders `BC5_1_0203`, `BC6_2_0203` and
`BC7_3_0203`, where the files are named BC1, BC2 and BC3. Three of them needed fixing
before they matched this layout (see `build_dataset.py` and `README.txt` that came with
them): BC05_D2 was cropped, BC06_D0 got the cavity ROI from its threshold files, and
BC07_D0 dye1 was cut to the 39 slices that dye2 covers.

| Folder | File | Content |
| --- | --- | --- |
| `imagesTr/` | `<STACK>_dye1_0000.tif`, `<STACK>_dye2_0000.tif` | (Z, H, W) uint8, one dye per file, 39–53 slices, about 400–500 px per side (varies by stack). The ImageJ ROI saved in the file outlines the bone cavity |
| `labelsTr/` | `<STACK>_dye1.tif`, `<STACK>_dye2.tif` | (Z, H, W) 0/1 dye ground truth (thresholded dye vs background) |

Settings in `contract.py` that follow from this data:

| Setting | Value | Why |
| --- | --- | --- |
| `SPECIMEN_OF` | `BC##_D#` → `BC##` | every day of one bone stays in one split; add new stacks here |
| `TEST_CASES` | `["BC08_D0", "BC08_D2"]` | locked test set: bone BC08, both days (set 2026-12-08). Score it once, at the end |
| `N_FOLDS` | 5 | cross-validation over the other 6 bones, 1–2 whole bones per fold (as in the spec) |
| `SURFACE_RULE` | `"first"` | slice 0 is the surface as acquired; the spec's "brighter end" rule disagrees between days |
| `Z_SPACING_UM` | `None` | z step unknown; run the converter with `--z-spacing-unknown` (records 1.0 as a placeholder) until it is known |
| `SPACING_RTOL` | 0.5% | day 0 and day 2 xy spacing differ by 0.16% (< 1 px) |

## Run order

Run every command from inside `unet25d/`, not the repository root. The root holds the
older 2D pipeline, whose `contract.py`, `infer.py` and other modules share names with
the ones here.

```bash
cd unet25d
export UNET_DATA_ROOT=/projects/HaaseLab/capstone/capstone_data/unet25d_prepared   # output, writable
python prepare_split_dyes.py --src /projects/HaaseLab/capstone/capstone_data/dataset \
                             --z-spacing-unknown   # 1. dataset/ -> imagesTr/, labelsTr/, dyeTr/
python plan.py                           # 2. -> plan.json (commit it)
python verify.py --plan plan.json        # 3. pre-training checks
K=5 sbatch train.sbatch                  # 4. 5 folds on the cluster (or: python train.py --plan plan.json --fold 0 --k 5)
python evaluate.py --plan plan.json --k 5 --split val --save-masks   # 5. CV score per bone
python dye_threshold.py --inspect        # 6. per-dye intensities inside the cavity
python dye_threshold.py --fit            #    thresholds that best match the dye ground truth
python dye_threshold.py --thresholds T0 T1 --roi-dir eval/k5/val/masks --out eval/dye_val
python -m pytest                         # unit tests
```

### Step 1: preparing the data

`prepare_split_dyes.py` reads the delivered folders (never writes to them) and writes to
`$UNET_DATA_ROOT`:

- `imagesTr/<STACK>.tif`: (5, 2, H, W) float32 raw intensities, top 5 slices, slice 0 =
  surface, channel 0 = dye1, channel 1 = dye2.
- `labelsTr/<STACK>.tif`: (H, W) uint8 cavity mask, rasterised from the dye1 file's ROI.
  Polygon, freehand, traced, rectangle, oval and composite ROIs are supported. A composite
  ROI's outlines are filled together (even-odd), so an outline inside another is a hole.
- `dyeTr/<STACK>.tif`: (2, H, W) uint8 dye ground truth of slice 0, used by step 6.

`prepare_slices.py` is the spec's original step 1, for stacks that hold both dyes in one
file plus a separate 2D cavity mask. It isn't needed for the current data.

### Step 6: dye thresholding

A thresholding step, not part of the network: on the surface slice, a pixel is dye in
channel d if its raw intensity is strictly above `T_d` and it lies inside the cavity
mask. Channels are independent, so a pixel can be dye in both.

- `--inspect` prints intensity percentiles inside the cavity for each dye and image, and
  the true dye fraction when `dyeTr/` exists.
- `--fit` picks, per dye, the threshold with the best mean Dice against `dyeTr/`. It is
  fitted and scored on the same images, so that Dice is optimistic.
- The cavity ROI is the true masks (`labelsTr/`) by default, or the U-Net's predicted
  masks with `--roi-dir` (from `evaluate.py --save-masks`).
- Output in `--out` (default `eval/dye/`): `masks/<STACK>.tif`, (C, H, W) uint8 with
  1 = dye, and `dye_summary.csv` with cavity pixels, dye pixels, dye fraction of the
  cavity and the threshold per image and dye, plus Dice and IoU against the ground truth
  when it exists.

## Layout

| File | Role |
| --- | --- |
| `contract.py` | fixed parameters, shapes, axis order, data settings |
| `data.py`, `fingerprint.py`, `unet2d.py`, `losses.py`, `infer.py`, `metrics.py`, `dye.py` | team modules (import only `contract.py`) |
| `wiring.py` | the only way scripts reach team modules |
| `prepare_split_dyes.py`, `prepare_slices.py`, `plan.py`, `verify.py`, `train.py`, `evaluate.py`, `dye_threshold.py`, `train.sbatch` | scripts |
| `tests/` | one pytest file per module |

Outputs (not in Git): `runs/k<k>/fold<N>/` (`log.csv`, `latest.pt`, `best.pt`,
`config.json`) and `eval/k<k>/<val|test>/` (`per_case.csv`, `summary.json`, `masks/`,
`probs/`). Runs are split by k so the k = 1, 3, 5 comparison does not overwrite itself.
