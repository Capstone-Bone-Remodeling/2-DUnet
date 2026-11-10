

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
  

  
