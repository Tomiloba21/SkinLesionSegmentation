# SkinLesionSegmentation
# ISIC 2018 Skin Lesion Segmentation

![Sample Segmentation Results](predictions.png)

## Project Overview
This project implements a state-of-the-art deep learning solution for segmenting skin lesions from the ISIC 2018 dataset. The system uses a U-Net++ architecture with EfficientNet-b5 encoder and advanced training techniques to achieve high-precision segmentation of skin lesions in dermoscopic images.

Key features:
- Advanced U-Net++ architecture with EfficientNet-b5 backbone
- Mixed precision training and gradient checkpointing
- Comprehensive data augmentation pipeline
- Test-time augmentation (TTA) for improved predictions
- Multi-metric evaluation (Dice, IoU, Precision, Recall, F1)
- Detailed training visualization and prediction analysis

## Dataset
The International Skin Imaging Collaboration (ISIC) 2018 dataset contains dermoscopic images of skin lesions with corresponding segmentation masks. The dataset includes:

- 2594 training images
- 100 validation images
- 1000 test images

Example images and masks are stored in the following directory structure:
```
ISIC_2018/
├── ISIC2018_Task1-2_Training_Input/
├── ISIC2018_Task1_Training_GroundTruth/
├── ISIC2018_Task1-2_Validation_Input/
├── ISIC2018_Task1_Validation_GroundTruth/
└── ISIC2018_Task1-2_Test_Input/
```

## Requirements
To run this project, you'll need:

- Python 3.8+
- PyTorch 1.12+
- CUDA 11.6 (for GPU acceleration)
- Segmentation Models PyTorch
- Albumentations
- OpenCV
- scikit-learn
- matplotlib

Install dependencies:
```bash
pip install -r requirements.txt
```

## Project Structure
```
isic_segmentation/
├── config.py             # Configuration parameters
├── dataset.py            # Dataset loading and preprocessing
├── model.py              # Model architecture and loss functions
├── metrics.py            # Evaluation metrics
├── train.py              # Training loop and utilities
├── visualize.py          # Visualization functions
├── main.py               # Main execution script
├── requirements.txt      # Python dependencies
└── README.md             # Project documentation
```

## Usage

### Training
To train the model with default parameters:
```bash
python main.py
```

Training options can be modified in `config.py`:
```python
# Model parameters
MODEL_NAME = 'efficientnet-b5'
ARCHITECTURE = 'UnetPlusPlus'
IMG_SIZE = (384, 384)

# Training parameters
BATCH_SIZE = 8
NUM_EPOCHS = 120
LR = 3e-5
```

### Inference
To perform inference and generate visualizations:
```python
from model import create_model
from visualize import predict_and_visualize

# Load trained model
model = create_model()
model.load_state_dict(torch.load('path/to/model.pth'))

# Create dataset
val_dataset = ISICDataset(
    image_dir=Config.ISIC2018_VAL_IMAGE_DIR,
    mask_dir=Config.ISIC2018_VAL_MASK_DIR,
    transform=Config.VAL_TRANSFORMS
)

# Generate predictions with TTA
predict_and_visualize(model, val_dataset, num_samples=5, use_tta=True)
```

### Results
Typical performance metrics on validation set:

| Metric       | Value   |
|--------------|---------|
| Dice Score   | 0.8342   |
| IoU          | 0.7151  |
| Precision    | 0.885   |
| Recall       | 0.921   |
| F1 Score     | 0.8339   |

![Training History](training_history.png)

## Key Features
1. **Advanced Architecture**: U-Net++ with EfficientNet-b5 encoder
2. **Optimized Training**:
   - Mixed precision training
   - Gradient checkpointing
   - Cyclic learning rate scheduling
   - Early stopping
3. **Comprehensive Augmentation**:
   - Spatial transformations (flips, rotation, scaling)
   - Photometric adjustments (brightness, contrast)
   - Noise and blur effects
   - Coarse dropout
4. **Multi-loss Function**: Combination of Dice, BCE and Focal Tversky losses
5. **Test-time Augmentation**: Horizontal/Vertical flips and rotations for improved predictions

## Customization
The project can be easily customized:

1. **Model Architecture**: Choose from:
   ```python
   ARCHITECTURE = 'UnetPlusPlus'  # Options: 'Unet', 'UnetPlusPlus', 'DeepLabV3Plus', 'FPN', 'MAnet'
   ```

2. **Backbone Selection**:
   ```python
   MODEL_NAME = 'efficientnet-b5'  # Any encoder supported by SMP
   ```

3. **Loss Function**:
   ```python
   # In train.py
   criterion = ComboLoss(weights={'dice': 0.5, 'bce': 0.3, 'focal': 0.2})
   ```



## References
1. [ISIC 2018 Challenge](https://challenge2018.isic-archive.com/)
2. [Segmentation Models PyTorch](https://github.com/qubvel/segmentation_models.pytorch)
3. [U-Net++: A Nested U-Net Architecture for Medical Image Segmentation](https://arxiv.org/abs/1807.10165)
4. [EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks](https://arxiv.org/abs/1905.11946)

---
**Note**: This project is for research purposes only and not intended for clinical use.