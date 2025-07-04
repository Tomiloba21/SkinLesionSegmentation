import torch
import random
import numpy as np
from dataset import create_data_loaders
from model import create_model
from train import train_model
from visualize import plot_training_history, predict_and_visualize
from config import Config

def main():
    # Set random seeds
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # Create data loaders
    train_loader, val_loader = create_data_loaders()
    
    # Initialize model
    model = create_model()
    print(f"Model: {Config.ARCHITECTURE} with {Config.MODEL_NAME} encoder")
    print(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Train model
    trained_model, history, best_metrics = train_model(model, train_loader, val_loader)
    
    # Visualize results
    print("\nBest validation metrics:")
    for metric, value in best_metrics.items():
        print(f"{metric}: {value:.4f}")
    
    # Visualize predictions
    predict_and_visualize(trained_model, val_dataset, use_tta=False)
    if Config.USE_TTA:
        predict_and_visualize(trained_model, val_dataset, use_tta=True)

if __name__ == "__main__":
    main()