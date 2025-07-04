import matplotlib.pyplot as plt
import numpy as np
import torch
from metrics import calculate_dice_score, calculate_iou_score
from config import Config

def plot_training_history(history):
    plt.figure(figsize=(24, 12))

    # Plot losses
    plt.subplot(2, 3, 1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Loss Curves')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(alpha=0.3)

    # Plot metrics
    plt.subplot(2, 3, 2)
    plt.plot(history['train_dice'], label='Train Dice')
    plt.plot(history['val_dice'], label='Val Dice')
    plt.plot(history['train_iou'], '--', label='Train IoU')
    plt.plot(history['val_iou'], '--', label='Val IoU')
    plt.title('Segmentation Metrics')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(alpha=0.3)

    # Plot precision-recall
    plt.subplot(2, 3, 3)
    plt.plot(history['train_precision'], label='Train Precision')
    plt.plot(history['val_precision'], label='Val Precision')
    plt.plot(history['train_recall'], '--', label='Train Recall')
    plt.plot(history['val_recall'], '--', label='Val Recall')
    plt.title('Precision & Recall')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(alpha=0.3)

    # Plot F1 score
    plt.subplot(2, 3, 4)
    plt.plot(history['train_f1'], label='Train F1')
    plt.plot(history['val_f1'], label='Val F1')
    plt.title('F1 Score')
    plt.xlabel('Epoch')
    plt.ylabel('Score')
    plt.legend()
    plt.grid(alpha=0.3)

    # Plot learning rate
    plt.subplot(2, 3, 5)
    plt.plot(history['lr'])
    plt.title('Learning Rate')
    plt.xlabel('Epoch')
    plt.ylabel('Learning Rate')
    plt.yscale('log')
    plt.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
    plt.show()

def predict_and_visualize(model, dataset, num_samples=5, use_tta=False):
    model.eval()
    indices = np.random.choice(len(dataset), num_samples, replace=False)

    fig, axes = plt.subplots(num_samples, 5, figsize=(20, 5*num_samples))
    if num_samples == 1:
        axes = axes.reshape(1, -1)

    # Denormalization parameters
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    with torch.no_grad():
        for idx, data_idx in enumerate(indices):
            # Get original image and mask tensors
            image_tensor, mask_tensor = dataset[data_idx]

            # Create batch and move to device
            image_batch = image_tensor.unsqueeze(0).to(Config.DEVICE)

            # Get prediction (with or without TTA)
            if use_tta:
                final_pred = predict_with_tta(model, image_batch)
            else:
                pred = model(image_batch)
                final_pred = torch.sigmoid(pred)

            # Convert to numpy arrays
            pred_np = final_pred.squeeze().cpu().numpy()
            mask_np = mask_tensor.squeeze().numpy()

            # Process image tensor for display
            img_display = image_tensor.numpy().transpose(1, 2, 0)  # (H, W, C)
            img_display = img_display * std + mean  # Denormalize
            img_display = np.clip(img_display, 0, 1)

            # Handle grayscale edge case
            if img_display.shape[-1] == 1:
                img_display = np.concatenate([img_display]*3, axis=-1)

            # Binarize prediction
            pred_binary = (pred_np > Config.THRESHOLD).astype(np.uint8)

            # Calculate metrics
            dice_score = calculate_dice_score(torch.tensor(pred_binary),
                                             torch.tensor(mask_np))
            iou_score = calculate_iou_score(torch.tensor(pred_binary),
                                           torch.tensor(mask_np))

            # Original image
            axes[idx, 0].imshow(img_display)
            axes[idx, 0].set_title('Original Image')
            axes[idx, 0].axis('off')

            # Ground truth mask
            axes[idx, 1].imshow(mask_np, cmap='gray')
            axes[idx, 1].set_title('Ground Truth')
            axes[idx, 1].axis('off')

            # Prediction
            axes[idx, 2].imshow(pred_np, cmap='gray')
            axes[idx, 2].set_title(f'Prediction\nDice: {dice_score:.3f}, IoU: {iou_score:.3f}')
            axes[idx, 2].axis('off')

            # Prediction overlay
            overlay = img_display.copy()
            overlay[pred_binary == 1] = [1, 0, 0]  # Red overlay
            axes[idx, 3].imshow(overlay)
            axes[idx, 3].set_title('Prediction Overlay')
            axes[idx, 3].axis('off')

            # True vs Pred comparison
            comparison = img_display.copy()
            comparison[mask_np == 1] = [0, 1, 0]  # Green for ground truth
            comparison[pred_binary == 1] = [1, 0, 0]  # Red for prediction
            axes[idx, 4].imshow(comparison)
            axes[idx, 4].set_title('True vs Pred Overlay')
            axes[idx, 4].axis('off')

    plt.tight_layout()
    plt.savefig('predictions.png', dpi=120)
    plt.show()




def predict_with_tta(model, image):
    """Enhanced TTA implementation"""
    model.eval()
    preds = []

    with torch.no_grad():
        # Original prediction
        pred = model(image)
        preds.append(torch.sigmoid(pred))

        # Horizontal flip
        flipped_h = torch.flip(image, [3])
        pred_h = model(flipped_h)
        preds.append(torch.flip(torch.sigmoid(pred_h), [3]))

        # Vertical flip
        flipped_v = torch.flip(image, [2])
        pred_v = model(flipped_v)
        preds.append(torch.flip(torch.sigmoid(pred_v), [2]))

        # Diagonal flip (both)
        flipped_d = torch.flip(image, [2, 3])
        pred_d = model(flipped_d)
        preds.append(torch.flip(torch.sigmoid(pred_d), [2, 3]))

        # Rotations
        for k in [1, 2, 3]:  # 90, 180, 270 degrees
            rotated = torch.rot90(image, k, [2, 3])
            pred_r = model(rotated)
            preds.append(torch.rot90(torch.sigmoid(pred_r), -k, [2, 3]))  # Rotate back

    # Average all predictions
    return torch.mean(torch.stack(preds), dim=0)

def predict_with_tta_numpy(model, image):
    """
    Perform TTA using numpy operations to avoid stride issues
    """
    model.eval()
    preds = []

    with torch.no_grad():
        # Original prediction
        pred = model(image)
        pred = torch.sigmoid(pred)
        preds.append(pred)

        # Convert to numpy for rotations
        image_np = image.squeeze().cpu().numpy()

        # Perform rotations in numpy
        for k in [1, 2, 3]:  # 90, 180, 270 degrees
            # Rotate image (assuming CHW format)
            rotated_np = np.rot90(image_np, k=k, axes=(1, 2)).copy()  # .copy() ensures contiguous memory
            rotated_tensor = torch.from_numpy(rotated_np).unsqueeze(0).to(Config.DEVICE)

            # Get prediction
            tta_pred = model(rotated_tensor)
            tta_pred = torch.sigmoid(tta_pred)

            # Convert back to numpy and rotate back
            tta_pred_np = tta_pred.squeeze().cpu().numpy()
            # Rotate back (use -k to reverse rotation)
            tta_pred_corrected_np = np.rot90(tta_pred_np, k=-k, axes=(0, 1)).copy()

            # Convert back to tensor
            tta_pred_corrected = torch.from_numpy(tta_pred_corrected_np).unsqueeze(0).unsqueeze(0).to(Config.DEVICE)
            preds.append(tta_pred_corrected)

    # Average all predictions
    final_pred = torch.mean(torch.stack(preds), dim=0)
    return final_pred