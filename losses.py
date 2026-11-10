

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

    return F.cross_entropy(logits,target)
# ------------------------------------------------------------------------

# 3. Combined Dice + CE loss at each resolution change/stage
def dice_ce_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:

  ce = cross_entropy_loss(logits, target)

  probs = F.softmax(logits,dim=1)
  num_classes = logits.shape[1]
  target_onehot = F.onehot(target, num_classes=num_classes).permute(0,3,1,2).float()
  dice = dice_loss(probs, target_onehot)

  return ce + dice

# -----------------------------------------------------------------------------------------
# 4. Downsample the ground-truth mask to match an auxiliary output's
#    resolution MUST use nearest-neighbor 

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

#    Standard nnU-Net schemeeach progressively lower-resolution stage gets
#    half the weight of the one above it (full resolution matters most, but
#    every included stage still contributes gradient).

def compute_ds_weights(num_stages: int) -> torch.Tensor:
    weights = torch.tensor([1.0 / (2 ** i) for i in range(num_stages)])
    return weights / weights.sum()
# ---------------------------------------------------------------------
 
# 6. Full deep-supervision loss combines every stage into one scalar

def deep_supervision_loss(outputs: list, target_mask: torch.Tensor, weights: torch.Tensor = None) -> torch.Tensor:
    """
    outputs: list of logit tensors, one per decoder stage that has an
             auxiliary head, ORDERED FROM FULL RESOLUTION TO LOWEST
             RESOLUTION (outputs[0] = full-res final output, outputs[-1] =
             coarsest auxiliary output). Does NOT include the two
             lowest-resolution decoder stages -- those have no loss term.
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
    # Minimal shape/logic sanity check -- run in an environment with PyTorch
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
 

  
