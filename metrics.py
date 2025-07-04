import torch
from collections import defaultdict

def calculate_dice_score(pred, target, smooth=1e-5): 
    intersection = (pred * target).sum()
    return (2. * intersection + smooth) / (pred.sum() + target.sum() + smooth)
    

def calculate_iou_score(pred, target, smooth=1e-5):
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    return (intersection + smooth) / (union + smooth)


class MetricTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.metrics = defaultdict(float)
        self.count = 0

    def update(self, loss, outputs, targets):
        preds = (torch.sigmoid(outputs) > Config.THRESHOLD).float()

        # Calculate confusion matrix components
        tp = (preds * targets).sum().item()
        fp = (preds * (1 - targets)).sum().item()
        fn = ((1 - preds) * targets).sum().item()
        tn = ((1 - preds) * (1 - targets)).sum().item()

        # Update metrics
        self.metrics['loss'] += loss
        self.metrics['tp'] += tp
        self.metrics['fp'] += fp
        self.metrics['fn'] += fn
        self.metrics['tn'] += tn
        self.count += 1

    def get_means(self):
        count = max(self.count, 1)
        tp = self.metrics['tp']
        fp = self.metrics['fp']
        fn = self.metrics['fn']
        tn = self.metrics['tn']

        # Calculate derived metrics
        dice = (2 * tp) / (2 * tp + fp + fn + 1e-8)
        iou = tp / (tp + fp + fn + 1e-8)
        precision = tp / (tp + fp + 1e-8)
        recall = tp / (tp + fn + 1e-8)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
        accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-8)
        specificity = tn / (tn + fp + 1e-8)

        return {
            'loss': self.metrics['loss'] / count,
            'dice': dice,
            'iou': iou,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'accuracy': accuracy,
            'specificity': specificity,
            'tp': tp,
            'fp': fp,
            'fn': fn,
            'tn': tn
        }