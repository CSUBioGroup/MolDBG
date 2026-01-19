import torch
import torch.nn as nn
from torchmetrics import Metric
from torchmetrics.functional.classification import (
    binary_auroc, 
    binary_average_precision, 
    binary_precision_recall_curve,
    binary_accuracy,
    binary_precision,
    binary_recall,
    binary_f1_score,
    binary_matthews_corrcoef,
    binary_confusion_matrix
)

class DiceLoss(nn.Module):
    """
    Flexible Dice Loss for 1D token classification.
    Supports both [B, T] and [B, T, 2] input formats.
    For [B, T, 2], can choose between single-class or multi-class Dice.
    
    Args:
        mode (str): 'single' for positive class only, 'multi' for both classes average
        ignore_index (int, optional): Specifies a target value that is ignored.
        smooth (float): Smoothing factor.
        eps (float): Epsilon for numerical stability.
        from_logits (bool): If True, apply sigmoid/softmax to input.
    """
    def __init__(self, 
                 mode: str = 'multi',  # 'single' or 'multi'
                 ignore_index: int = None, 
                 smooth: float = 1e-6, 
                 eps: float = 1e-7, 
                 from_logits: bool = True):
        super().__init__()
        self.mode = mode
        self.ignore_index = ignore_index
        self.smooth = smooth
        self.eps = eps
        self.from_logits = from_logits
        
        if mode not in ['single', 'multi']:
            raise ValueError(f"mode must be 'single' or 'multi', got {mode}")

    def soft_dice_score(self, output: torch.Tensor, target: torch.Tensor, 
                       smooth: float = 1e-6, eps: float = 1e-7) -> torch.Tensor:
        """From smp.utils.losses"""
        assert output.size() == target.size()
        intersection = torch.sum(output * target)
        cardinality = torch.sum(output + target)
        dice_score = (2.0 * intersection + smooth) / (cardinality + smooth).clamp_min(eps)
        return dice_score

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: [B, T] or [B, T, 2] - raw logits
            targets: [B, T] - ground truth labels (0, 1, or ignore_index)
        Returns:
            scalar loss
        """
        if logits.dim() == 3 and logits.shape[-1] == 1:
            logits = logits.squeeze(-1)

        if logits.dim() == 2:  # [B, T] - 单个 logits
            return self._process_2d_logits(logits, targets)
        elif logits.dim() == 3:  # [B, T, 2] - 两个 logits
            return self._process_3d_logits(logits, targets)
        else:
            raise ValueError(f"Expected 2D or 3D logits, got {logits.shape}")

    def _process_2d_logits(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Flatten
        logits_flat = logits.view(-1)      # [B*T]
        targets_flat = targets.view(-1)    # [B*T]

        # Apply ignore_index mask
        if self.ignore_index is not None:
            valid_mask = targets_flat != self.ignore_index
            logits_flat = logits_flat[valid_mask]
            targets_flat = targets_flat[valid_mask]

        if targets_flat.numel() == 0:
            return logits_flat.new_tensor(0.0)

        # Convert targets to float
        targets_flat = targets_flat.float()

        # Apply sigmoid if needed
        if self.from_logits:
            probs_flat = torch.sigmoid(logits_flat)
        else:
            probs_flat = logits_flat

        # Compute Dice score and loss
        dice = self.soft_dice_score(probs_flat, targets_flat, smooth=self.smooth, eps=self.eps)
        return 1.0 - dice

    def _process_3d_logits(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Flatten targets
        targets_flat = targets.view(-1)  # [B*T]

        # Apply ignore_index mask
        if self.ignore_index is not None:
            valid_mask = targets_flat != self.ignore_index
        else:
            valid_mask = torch.ones_like(targets_flat, dtype=torch.bool)

        if not valid_mask.any():
            return logits.new_tensor(0.0)

        # Get valid logits and targets
        valid_logits = logits.view(-1, 2)[valid_mask]  # [N_valid, 2]
        valid_targets = targets_flat[valid_mask]       # [N_valid]

        # Apply softmax to get probabilities
        if self.from_logits:
            valid_probs = torch.softmax(valid_logits, dim=-1)  # [N_valid, 2]
        else:
            valid_probs = valid_logits  # assume already probabilities

        # Choose calculation method based on mode
        if self.mode == 'single':
            return self._compute_single_class_dice(valid_probs, valid_targets)
        elif self.mode == 'multi':
            return self._compute_multi_class_dice(valid_probs, valid_targets)

    def _compute_single_class_dice(self, probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """only positive Dice Loss"""
        # Get positive class probabilities [N_valid]
        pos_probs = probs[:, 1]
        # Convert targets to positive class mask [N_valid]
        pos_targets = (targets == 1).float()

        dice = self.soft_dice_score(pos_probs, pos_targets, smooth=self.smooth, eps=self.eps)
        return 1.0 - dice

    def _compute_multi_class_dice(self, probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """all Dice Loss"""
        # Convert targets to one-hot [N_valid, 2]
        targets_onehot = torch.zeros_like(probs)
        targets_onehot.scatter_(1, targets.long().unsqueeze(1), 1.0)  # [N_valid, 2]

        # Calculate Dice for each class
        dice_scores = []
        for class_idx in [0, 1]:
            class_probs = probs[:, class_idx]      # [N_valid]
            class_targets = targets_onehot[:, class_idx]  # [N_valid]
            
            dice = self.soft_dice_score(class_probs, class_targets, smooth=self.smooth, eps=self.eps)
            dice_scores.append(dice)

        # Average of both classes
        avg_dice = torch.mean(torch.stack(dice_scores))
        return 1.0 - avg_dice


class WBCELoss(nn.Module):
    
    def __init__(self, pos_weight_value=1.0, reduction="mean", ignore_index=None):
        super().__init__()
        self.pos_weight_value = pos_weight_value
        self.ignore_index = ignore_index

        # BCEWithLogitsLoss
        pos_weight = torch.tensor([self.pos_weight_value],dtype=torch.float32)
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction=reduction)
        
    def forward(self, logits, targets):
        """
        logits:  [Batch, Length, 1]
        targets: [Batch, Length]  (label is 0 或 1,pad is ignore_index)
        """
        if logits.dim() == 2 and logits.shape[-1] == 1: 
            logits = logits.squeeze(-1)
        targets = targets.float()  
        
        if self.ignore_index is not None:
            mask = (targets != self.ignore_index)
            
            valid_logits = logits[mask]
            valid_targets = targets[mask]
        else:
            valid_logits = logits
            valid_targets = targets
            
        loss = self.criterion(valid_logits, valid_targets)
        return loss


class PktMetrics(Metric):
    full_state_update = True 
    
    def __init__(self, dist_sync_on_step=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        
        self.prefix = "val/"
        self.add_state("preds", default=[], dist_reduce_fx="cat")
        self.add_state("targets", default=[], dist_reduce_fx="cat")

    def update(self, preds: torch.Tensor, targets: torch.Tensor):
        # data temp
        self.preds.append(preds)
        self.targets.append(targets)

    def compute(self):
        if isinstance(self.preds, torch.Tensor):
            preds = self.preds
        else:
            preds = torch.cat(self.preds, dim=0)

        if isinstance(self.targets, torch.Tensor):
            targets = self.targets
        else:
            targets = torch.cat(self.targets, dim=0)
        targets = targets.long()
        
        if preds.ndim == 2 and preds.shape[1] == 1:
            preds = preds.squeeze(-1)
        preds = torch.sigmoid(preds)

        auroc = binary_auroc(preds, targets)
        auprc = binary_average_precision(preds, targets)

        # best F1
        precisions, recalls, thresholds = binary_precision_recall_curve(preds, targets)
        
        p = precisions[:-1]
        r = recalls[:-1]
        
        f1_scores = 2 * (p * r) / (p + r + 1e-8)
        
        # best F1 and thresholds
        best_f1_idx = torch.argmax(f1_scores)
        best_threshold = thresholds[best_f1_idx]
        best_f1 = f1_scores[best_f1_idx]

        hard_preds = (preds >= best_threshold).long()

        acc = binary_accuracy(hard_preds, targets)
        precision = binary_precision(hard_preds, targets)
        recall = binary_recall(hard_preds, targets)
        mcc = binary_matthews_corrcoef(hard_preds, targets)

        results = {
            f"{self.prefix}pkt_auroc": auroc,
            f"{self.prefix}pkt_auprc": auprc,
            f"{self.prefix}pkt_f1": best_f1,          
            f"{self.prefix}pkt_precision": precision, 
            f"{self.prefix}pkt_recall": recall,      
            f"{self.prefix}pkt_acc": acc,
            f"{self.prefix}pkt_mcc": mcc,
            f"{self.prefix}best_threshold": best_threshold 
        }
        
        return results

    def compute_optimal_precision_metrics(self):
        preds = torch.cat(self.preds, dim=0)
        targets = torch.cat(self.targets, dim=0).long()

        if preds.ndim == 2 and preds.shape[1] == 1:
            preds = preds.squeeze(-1)
        
        preds = torch.sigmoid(preds)
        precision, recall, thresholds = binary_precision_recall_curve(preds, targets)

        valid_mask = recall > 0
        
        if valid_mask.sum() == 0:
            f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
            best_idx = torch.argmax(f1_scores)
        else:
            valid_precision = precision[valid_mask]
            valid_indices = torch.arange(len(precision), device=preds.device)[valid_mask]
            
            max_p = torch.max(valid_precision)
            
            candidates = valid_indices[valid_precision == max_p]
            best_idx = candidates[0]

        if best_idx >= len(thresholds):
            best_thresh = thresholds[-1]
        else:
            best_thresh = thresholds[best_idx]

        hard_preds = (preds >= best_thresh).long()
        tn, fp, fn, tp = binary_confusion_matrix(hard_preds, targets).flatten()
        
        res_precision = tp / (tp + fp + 1e-8)
        res_recall = tp / (tp + fn + 1e-8)
        res_f1 = 2 * res_precision * res_recall / (res_precision + res_recall + 1e-8)
        
        return {
            f"{self.prefix}best_prec_threshold": best_thresh,
            f"{self.prefix}best_prec_precision": res_precision,
            f"{self.prefix}best_prec_recall": res_recall,
            f"{self.prefix}best_prec_f1": res_f1,
            f"{self.prefix}best_prec_TP": tp,
        }