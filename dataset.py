import os
import cv2
import numpy as np
import torch
from pydicom import dcmread
from config import Config
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset

class ISICDataset(Dataset):
    def __init__(self, image_dir, mask_dir=None, transform=None, is_dicom=False, test_mode=False):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.is_dicom = is_dicom
        self.test_mode = test_mode
        self.images = []
        self.masks = []
        self._validate_dirs()
        self._preload_data()

    def _validate_dirs(self):
        if not os.path.exists(self.image_dir):
            raise ValueError(f"Image directory does not exist: {self.image_dir}")

        if self.mask_dir and not self.test_mode and not os.path.exists(self.mask_dir):
            raise ValueError(f"Mask directory does not exist: {self.mask_dir}")

        print(f"✓ Validated directories - Images: {self.image_dir}")
        if self.mask_dir and not self.test_mode:
            print(f"✓ Validated directories - Masks: {self.mask_dir}")

    def _preload_data(self):

        extensions = ('.dcm',) if self.is_dicom else ('.jpg', '.png', '.jpeg')

        all_files = os.listdir(self.image_dir)
        self.images = sorted([f for f in all_files if f.lower().endswith(extensions)])

        if len(self.images) == 0:
            raise ValueError(f"No valid images found in {self.image_dir} with extensions {extensions}")

        print(f"Found {len(self.images)} images in {self.image_dir}")

        if self.mask_dir and not self.test_mode:
            self.masks = []
            valid_images = []
            missing_masks = 0

            for img_file in self.images:
                base_name = os.path.splitext(img_file)[0]
                potential_mask_paths = [
                    os.path.join(self.mask_dir, f"{base_name}_segmentation.png"),
                    os.path.join(self.mask_dir, f"{base_name}.png"),
                    os.path.join(self.mask_dir, f"{base_name}_mask.png"),
                    os.path.join(self.mask_dir, f"{base_name}_segmentation.jpg"),
                ]

                mask_found = False
                for mask_path in potential_mask_paths:
                    if os.path.exists(mask_path):
                        self.masks.append(mask_path)
                        valid_images.append(img_file)
                        mask_found = True
                        break

                if not mask_found:
                    missing_masks += 1
                    if missing_masks <= 5:
                        print(f"⚠️ Missing mask for {img_file}")

            if missing_masks > 5:
                print(f"⚠️ ...and {missing_masks - 5} more missing masks")

            self.images = valid_images
            print(f"Found {len(self.masks)} matching masks in {self.mask_dir}")

            if len(self.masks) == 0:
                raise ValueError(f"No valid mask files found that match images in {self.mask_dir}")

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        try:
            if self.is_dicom:
                dicom = dcmread(img_path)
                img = dicom.pixel_array.astype(np.float32)
                img = (img - img.min()) / (img.max() - img.min() + 1e-8) * 255.0
                img = img.astype(np.uint8)
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            else:
                img = cv2.imread(img_path)
                if img is None:
                    raise ValueError(f"Failed to load image at {img_path}")
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        except Exception as e:
            raise ValueError(f"Error loading image at {img_path}: {str(e)}")

        mask = np.zeros(img.shape[:2], dtype=np.float32)
        if self.mask_dir and not self.test_mode:
            mask_path = self.masks[idx]
            try:
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise ValueError(f"Failed to load mask at {mask_path}")
                mask = (mask > 0).astype(np.float32)

                # Add label smoothing if enabled
                if Config.USE_LABEL_SMOOTHING:
                    mask = mask * (1 - Config.LABEL_SMOOTHING) + 0.5 * Config.LABEL_SMOOTHING
            except Exception as e:
                raise ValueError(f"Error loading mask at {mask_path}: {str(e)}")

        if self.transform:
            try:
                augmented = self.transform(image=img, mask=mask)
                img = augmented['image']
                mask = augmented['mask']
            except Exception as e:
                raise ValueError(f"Error applying transforms: {str(e)}")

        return img, mask.unsqueeze(0) if not self.test_mode else img

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def create_data_loaders():
    train_dataset = ISICDataset(
        image_dir=Config.ISIC2018_TRAIN_IMAGE_DIR,
        mask_dir=Config.ISIC2018_TRAIN_MASK_DIR,
        transform=Config.TRAIN_TRANSFORMS
    )

    val_dataset = ISICDataset(
        image_dir=Config.ISIC2018_VAL_IMAGE_DIR,
        mask_dir=Config.ISIC2018_VAL_MASK_DIR,
        transform=Config.VAL_TRANSFORMS
    )

    g = torch.Generator()
    g.manual_seed(42)

    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=g
    )

    return train_loader, val_loader