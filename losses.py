# losses.py
from contract import NUM_CLASSES, IGNORE_INDEX




import torch
import torch.nn as nn
import torch.nn.functional as F

# 1. dice loss function for use at each stage 

def dice_loss(probs: torch.Tensor, target_onehot: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
  
    dims = (0, 2, 3)  # sum over batch + spatial dims, keep classes separate
    intersection = torch.sum(probs * target_onehot, dim=dims)
    denominator = torch.sum(probs, dim=dims) + torch.sum(target_onehot, dim=dims)
    dice_per_class = (2 * intersection + eps) / (denominator + eps)
    return 1.0 - dice_per_class.mean()
  # ----------------------------------------------------------------

# 2. Cross-entropy loss function 
def cross_entropy_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """ format is (B,C,H,W) for logits and (B,H,W) for target"""
    return F.cross_entropy(logits, target, ignore_index=IGNORE_INDEX)
# ------------------------------------------------------------------------

# 3. Combined Dice + CE loss at each resolution change/stage
def dice_ce_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
  # no labeled voxels at this stage -> zero loss (CE would average over 0 and give nan).
  # logits.sum() * 0 keeps the result attached to the graph so backward() still works.
  if not (target != IGNORE_INDEX).any():
    return logits.sum() * 0.0

  ce = cross_entropy_loss(logits, target)

  probs = F.softmax(logits,dim=1)
  num_classes = logits.shape[1]
  # unlabeled voxels (IGNORE_INDEX) contribute nothing to Dice
  valid = (target != IGNORE_INDEX).unsqueeze(1).float()          # (B,1,H,W)
  safe_target = target.clamp(min=0)                               # -1 -> 0 so one_hot works
  target_onehot = F.one_hot(safe_target, num_classes=num_classes).permute(0,3,1,2).float()
  dice = dice_loss(probs * valid, target_onehot * valid)

  return ce + dice

# -----------------------------------------------------------------------------------------
# 4. Downsample the ground-truth mask to match an auxiliary output's
#    resolution must use nearest-neighbor 

def downsample_mask(mask: torch.Tensor, target_size: tuple) -> torch.Tensor:
    """
    mask:        (B, H, W) integer labels
    target_size: (target_H, target_W)
    """
    mask_float = mask.unsqueeze(1).float()  # (B, 1, H, W), float needed for interpolate
    downsampled = F.interpolate(mask_float, size=target_size, mode="nearest")
    return downsampled.squeeze(1).long()
 
# --------------------------------------------------------------------------- 
# 5. Deep-supervision stage weights, normalized to sum to 1

#    Standard nnU-Net scheme each progressively lower-resolution stage
#    half the weight of the one above it (full resolution matters most

def compute_ds_weights(num_stages: int) -> torch.Tensor:
    weights = torch.tensor([1.0 / (2 ** i) for i in range(num_stages)])
    return weights / weights.sum()
# ---------------------------------------------------------------------
 
# 6. Full deep-supervision loss combines every stage into one scalar

def deep_supervision_loss(outputs: list, target_mask: torch.Tensor, weights: torch.Tensor = None) -> torch.Tensor:
    """
    outputs: list of logit tensors, one per decoder stage that has an
             auxiliary head, from fullest to lowest res
             (outputs[0] = full-res final output, outputs[-1] =
             coarsest auxiliary output). Doesnt include the two
             lowest-resolution decoder stages --> those have no loss term.
    target_mask: (B, H, W) full-resolution integer ground truth.
    """
    if weights is None:
        weights = compute_ds_weights(len(outputs))
    weights = weights.to(target_mask.device)
 
    total_loss = 0.0
    for stage_output, w in zip(outputs, weights):
        _, _, h, w_dim = stage_output.shape
        stage_target = downsample_mask(target_mask, (h, w_dim))
        total_loss = total_loss + w * dice_ce_loss(stage_output, stage_target)
 
    return total_loss
 
 
if __name__ == "__main__":
    # run in an environment with PyTorch
    # installed (e.g. Colab) to confirm before relying on it in training.
    batch_size, n_classes = 2, 2
    full_res = (64, 64)
 
    # simulate 3 decoder outputs at decreasing resolution: 64x64, 32x32, 16x16
    outputs = [
        torch.randn(batch_size, n_classes, 64, 64),
        torch.randn(batch_size, n_classes, 32, 32),
        torch.randn(batch_size, n_classes, 16, 16),
    ]
    target_mask = torch.randint(0, n_classes, (batch_size, *full_res))
 
    loss = deep_supervision_loss(outputs, target_mask)
    print("Deep supervision loss:", loss.item())
 

  