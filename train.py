import torch
import os
from metrics import MetricTracker
from config import Config

def train_model(model, train_loader, val_loader):
    # Setup optimizer and scheduler
    base_optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=Config.LR,
        weight_decay=Config.WEIGHT_DECAY
    )
    
    scheduler = torch.optim.lr_scheduler.CyclicLR(
        base_optimizer,
        base_lr=1e-6,
        max_lr=3e-4,
        step_size_up=10,
        mode='triangular2'
    )
    
    criterion = ComboLoss(weights={'dice': 0.5, 'bce': 0.3, 'focal': 0.2})
    scaler = torch.cuda.amp.GradScaler(enabled=Config.USE_AMP)

    # Initialize best metrics with negative infinity
    best_metrics = {metric: float('-inf') for metric in Config.SAVE_BEST_METRICS}
    early_stop_counter = 0

    history = defaultdict(list)

    for epoch in range(Config.NUM_EPOCHS):
        current_lr = base_optimizer.param_groups[0]['lr']
        history['lr'].append(current_lr)

        # Training phase
        model.train()
        train_metrics = MetricTracker()

        for images, masks in train_loader:
            images = images.to(Config.DEVICE, non_blocking=True)
            masks = masks.to(Config.DEVICE, non_blocking=True)

            base_optimizer.zero_grad(set_to_none=True)

            # Mixed precision training
            with torch.cuda.amp.autocast(enabled=Config.USE_AMP):
                outputs = model(images)
                loss = criterion(outputs, masks)

            scaler.scale(loss).backward()
            scaler.unscale_(base_optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(base_optimizer)
            scaler.update()

            train_metrics.update(loss.item(), outputs.detach(), masks)

        # Validation phase
        model.eval()
        val_metrics = MetricTracker()

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(Config.DEVICE, non_blocking=True)
                masks = masks.to(Config.DEVICE, non_blocking=True)

                # Mixed precision validation
                with torch.cuda.amp.autocast(enabled=Config.USE_AMP):
                    outputs = model(images)
                    loss = criterion(outputs, masks)

                val_metrics.update(loss.item(), outputs, masks)

        # Get metrics
        train_means = train_metrics.get_means()
        val_means = val_metrics.get_means()

        # Update scheduler based on validation dice score
        scheduler.step(val_means['dice'])

        # Update history
        for metric in train_means:
            if metric not in ['tp', 'fp', 'fn', 'tn']:
                history[f'train_{metric}'].append(train_means[metric])
                history[f'val_{metric}'].append(val_means[metric])

        # Print epoch results
        print(f"\nEpoch {epoch+1}/{Config.NUM_EPOCHS} | LR: {current_lr:.2e}")
        print(f"Train - Loss: {train_means['loss']:.4f} | Dice: {train_means['dice']:.4f} | IoU: {train_means['iou']:.4f}")
        print(f"Val   - Loss: {val_means['loss']:.4f} | Dice: {val_means['dice']:.4f} | IoU: {val_means['iou']:.4f}")
        print(f"      - Precision: {val_means['precision']:.4f} | Recall: {val_means['recall']:.4f} | F1: {val_means['f1']:.4f}")

        # Save best models
        improved = False
        for metric_name in Config.SAVE_BEST_METRICS:
            if val_means[metric_name] > best_metrics[metric_name]:
                best_metrics[metric_name] = val_means[metric_name]
                save_path = os.path.join(Config.MODEL_SAVE_DIR, f'best_model_{metric_name}.pth')
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': base_optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'metric_value': val_means[metric_name],
                    'config': {k: v for k, v in vars(Config).items() if not k.startswith('__')}
                }, save_path)
                print(f"✅ New best {metric_name}: {val_means[metric_name]:.4f} | Model saved to {save_path}")
                improved = True

        # Early stopping
        if epoch >= Config.MIN_EPOCHS:
            if improved:
                early_stop_counter = 0
            else:
                early_stop_counter += 1
                print(f"⚠️ No improvement for {early_stop_counter}/{Config.EARLY_STOP_PATIENCE} epochs")

                if early_stop_counter >= Config.EARLY_STOP_PATIENCE:
                    print(f"🛑 Early stopping after {epoch+1} epochs!")
                    break

    # Plot training history
    plot_training_history(history)

    # Save final model
    final_model_path = os.path.join(Config.MODEL_SAVE_DIR, 'final_model.pth')
    torch.save(model.state_dict(), final_model_path)
    print(f"Saved final model to {final_model_path}")

    # Load best model based on dice score
    best_model_path = os.path.join(Config.MODEL_SAVE_DIR, 'best_model_dice.pth')
    if os.path.exists(best_model_path):
        try:
            checkpoint = torch.load(best_model_path, map_location=Config.DEVICE)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded best model with Dice: {checkpoint['metric_value']:.4f} from epoch {checkpoint['epoch']}")
        except Exception as e:
            print(f"Error loading best model: {str(e)}")
            print("Continuing with the last trained model...")
    else:
        print(f"Warning: Best model not found at {best_model_path}")

    return model, history, best_metrics





def save_model_checkpoint(model, optimizer, scheduler, epoch, metrics, filename):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'metrics': metrics,
        'config': {k: v for k, v in vars(Config).items() if not k.startswith('__')}
    }, filename)
