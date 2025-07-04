import os

class Config:
    # Dataset paths
    ISIC2018_TRAIN_IMAGE_DIR = '/content/drive/MyDrive/ISIC_2018/ISIC2018_Task1-2_Training_Input'
    ISIC2018_TRAIN_MASK_DIR = '/content/drive/MyDrive/ISIC_2018/ISIC2018_Task1_Training_GroundTruth'
    ISIC2018_VAL_IMAGE_DIR = '/content/drive/MyDrive/ISIC_2018/ISIC2018_Task1-2_Validation_Input'
    ISIC2018_VAL_MASK_DIR = '/content/drive/MyDrive/ISIC_2018/ISIC2018_Task1_Validation_GroundTruth'
    MODEL_SAVE_DIR = '/content/drive/MyDrive/ISIC_2018/models'

    # Model parameters
    MODEL_NAME = 'efficientnet-b5'
    ENCODER_WEIGHTS = 'imagenet'
    NUM_CLASSES = 1
    ACTIVATION = 'sigmoid'
    ARCHITECTURE = 'UnetPlusPlus'

    # Training parameters
    IMG_SIZE = (384, 384)
    BATCH_SIZE = 8
    NUM_EPOCHS = 120
    LR = 3e-5
    MIN_LR = 1e-6
    WEIGHT_DECAY = 1e-5
    EARLY_STOP_PATIENCE = 20
    MIN_EPOCHS = 30
    THRESHOLD = 0.5

    # Advanced options
    USE_AMP = True
    USE_GRADIENT_CHECKPOINTING = True
    USE_LABEL_SMOOTHING = True
    LABEL_SMOOTHING = 0.1
    USE_FOCAL_LOSS = True
    FOCAL_LOSS_GAMMA = 2.0
    USE_TTA = True

    # Device and workers
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    NUM_WORKERS = min(4, os.cpu_count() or 1)
    SAVE_BEST_METRICS = ['dice', 'iou', 'f1']

    # Transforms
    TRAIN_TRANSFORMS = A.Compose([
        A.Resize(*IMG_SIZE),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Affine(translate_percent=0.0625, scale=(0.85, 1.15), rotate=(-15, 15), p=0.5),
        A.OneOf([
            A.GaussianBlur(blur_limit=3, p=0.3),
            A.MedianBlur(blur_limit=3, p=0.3),
            A.MotionBlur(blur_limit=3, p=0.3),
        ], p=0.3),
        A.CoarseDropout(max_holes=8, max_height=32, max_width=32, mask_fill_value=0, p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

    VAL_TRANSFORMS = A.Compose([
        A.Resize(*IMG_SIZE),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

    TTA_TRANSFORMS = [
        A.HorizontalFlip(p=1.0),
        A.VerticalFlip(p=1.0),
        A.RandomRotate90(p=1.0)
    ]