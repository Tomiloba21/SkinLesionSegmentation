import segmentation_models_pytorch as smp
import torch.nn as nn
from config import Config

def create_model():
    architecture = Config.ARCHITECTURE.lower()
    params = {
        'encoder_name': Config.MODEL_NAME,
        'encoder_weights': Config.ENCODER_WEIGHTS,
        'in_channels': 3,
        'classes': Config.NUM_CLASSES
    }

    # Model selection logic remains same as original
    # ...

    if Config.USE_GRADIENT_CHECKPOINTING:
        model.encoder.set_gradient_checkpointing(True)
        
    return model.to(Config.DEVICE)

class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, gamma=1.0, smooth=1e-5):
        super(FocalTverskyLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, inputs, targets):
        inputs = torch.sigmoid(inputs)
        inputs_flat = inputs.view(-1)
        targets_flat = targets.view(-1)

        tp = (inputs_flat * targets_flat).sum()
        fp = ((1-targets_flat) * inputs_flat).sum()
        fn = (targets_flat * (1-inputs_flat)).sum()

        tversky = (tp + self.smooth) / (tp + self.alpha*fn + self.beta*fp + self.smooth)
        return (1 - tversky) ** self.gamma

class ComboLoss(nn.Module):
    def __init__(self, weights=None, smooth=1e-5):
        super(ComboLoss, self).__init__()
        self.weights = weights or {'dice': 0.5, 'bce': 0.3, 'focal': 0.2}
        self.smooth = smooth
        self.bce = nn.BCEWithLogitsLoss()
        self.focal = FocalTverskyLoss(gamma=Config.FOCAL_LOSS_GAMMA) if Config.USE_FOCAL_LOSS else None

    def forward(self, inputs, targets):
        losses = {}

        # BCE loss
        if 'bce' in self.weights:
            losses['bce'] = self.bce(inputs, targets)

        # Dice loss
        if 'dice' in self.weights:
            inputs_sigmoid = torch.sigmoid(inputs)
            inputs_flat = inputs_sigmoid.view(-1)
            targets_flat = targets.view(-1)

            intersection = (inputs_flat * targets_flat).sum()
            dice_loss = 1 - (2. * intersection + self.smooth) / (
                inputs_flat.sum() + targets_flat.sum() + self.smooth)
            losses['dice'] = dice_loss

        # Focal loss
        if 'focal' in self.weights and self.focal is not None:
            losses['focal'] = self.focal(inputs, targets)

        # Weighted combination
        total_loss = sum(self.weights[k] * losses[k] for k in losses)
        return total_loss