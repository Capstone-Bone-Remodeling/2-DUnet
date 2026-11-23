"""wiring.py: adapter between the scripts and the team modules.

prepare_slices.py, plan.py, verify.py, train.py and evaluate.py import only this file
(and contract.py, exposed as W.C). If a function name in a team module changes, fix it
here only.

Data location: set UNET_DATA_ROOT on each machine. It overrides the data_root stored
in plan.json, so one committed plan.json works everywhere.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

import contract as C
import data
import fingerprint
import infer
import losses
import metrics
import unet2d


# --------------------------------------------------------------------- data root
def data_root(plan: dict | None = None) -> Path:
    """UNET_DATA_ROOT if set, else plan['data_root']."""
    env = os.environ.get("UNET_DATA_ROOT")
    if env:
        return Path(env)
    if plan and plan.get("data_root"):
        return Path(plan["data_root"])
    raise SystemExit("data location unknown: set UNET_DATA_ROOT (or pass --data-root)")


# --------------------------------------------------------------------- files
read_tiff = data.read_tiff
read_spacing = data.read_spacing
write_prepared = data.write_prepared
list_cases = data.list_cases
load_case = data.load_case          # -> image (K_MAX, C, H, W), label (H, W), spacing (z, y, x)


def load_case_for_plan(plan: dict, case: str):
    """Load a case and resample it in xy to plan['target_spacing_xy'] if needed.

    Returns image (K_MAX, C, h, w) float32 raw intensities, label (h, w) uint8,
    original label (H, W) uint8.
    """
    image, label, spacing = load_case(data_root(plan), case)
    img_r, lbl_r = data.to_target_spacing(image, label, spacing, plan.get("target_spacing_xy"))
    return img_r, lbl_r, label


# --------------------------------------------------------------------- preprocessing
normalize = data.normalize               # (k, C, H, W) -> (k, C, H, W)
prepare_input = data.prepare_input       # (K_MAX, C, H, W), k -> (k*C, H, W)
resample_probs_xy = data.resample_probs_xy
spatial_transform = data.spatial_transform
sample_training_patch = data.sample_training_patch
sample_patch_start = data.sample_patch_start
mirror = data.mirror
TrainBatches = data.TrainBatches


def make_train_loader(plan: dict, cases: list, k: int, seed: int, num_workers: int = 0,
                      n_batches: int = C.ITERS_PER_EPOCH):
    """DataLoader of (x (B, k*C, h, w) float32, y (B, h, w) int64) augmented batches.

    cases: list of (image (K_MAX, C, H, W), label (H, W)) at the target spacing.
    """
    return data.make_train_loader(cases, k, plan["batch_size"], plan["patch_size"],
                                  n_batches, seed, num_workers)


# --------------------------------------------------------------------- fingerprint
def compute_fingerprint(root, case_ids: list[str]) -> dict:
    """fingerprint.compute_fingerprint over prepared cases, loaded one at a time."""
    return fingerprint.compute_fingerprint(
        (c, *load_case(root, c)) for c in case_ids)


# --------------------------------------------------------------------- model and loss
def build_model(plan: dict, k: int, deep_supervision: bool = True) -> torch.nn.Module:
    """UNet2D for k slices with the topology from plan.json."""
    return unet2d.build_from_plan(plan, k, deep_supervision)


def main_output(outputs) -> torch.Tensor:
    """Full-resolution logits (B, 2, H, W) from a tensor or a deep-supervision list."""
    return outputs[0] if isinstance(outputs, (list, tuple)) else outputs


compute_loss = losses.deep_supervision_loss    # (outputs, target (B, H, W)) -> scalar
deep_supervision_weights = losses.deep_supervision_weights


# --------------------------------------------------------------------- inference
def predict_probs(model, x: np.ndarray, plan: dict, mirror: bool = True) -> np.ndarray:
    """Sliding-window softmax. x (k*C, H, W) -> (2, H, W) float32."""
    return infer.predict_probs(model, x, tuple(plan["patch_size"]), mirror=mirror)


probs_to_mask = infer.probs_to_mask
keep_largest_component = infer.keep_largest_component

# --------------------------------------------------------------------- metrics
dice_iou = metrics.dice_iou
mean_sd = metrics.mean_sd

# --------------------------------------------------------------------- dye thresholding
import dye  # noqa: E402

threshold_dyes = dye.threshold_dyes      # (C, H, W) raw slice, thresholds, ROI -> (C, H, W) uint8
dye_stats = dye.dye_stats
roi_percentiles = dye.roi_percentiles

# --------------------------------------------------------------------- ImageJ ROIs (split-dye data)
read_imagej_roi = data.read_imagej_roi   # TIFF path -> decoded ROI dict or None
roi_to_mask = data.roi_to_mask           # ROI dict, (H, W) -> (H, W) uint8
dye_scores = dye.dye_scores              # dye masks, dye truth, ROI -> per-dye Dice/IoU in ROI
fit_threshold = dye.fit_threshold        # per-image ROI values, truths -> (threshold, mean Dice)
