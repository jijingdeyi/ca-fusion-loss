import glob
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torch
from natsort import natsorted
import numpy as np
import random

import albumentations as A
from albumentations.pytorch import ToTensorV2

from config import TEST_PATH, TRAIN_PATH

VAL_RATIO = 0.03
RANDOM_SEED = 42
NUM_WORKERS = 4
# Paper U-fuser run: batch_size=4 → 262 iterations / epoch.
TRAIN_BATCH_SIZE = 4


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)



class Hinet_Dataset(Dataset):
    def __init__(self, transforms_=A.Compose([ToTensorV2()]), 
                 files1=None, files2=None, data_path=None):
        """
        Args:
            transforms_: paired augmentations
            files1: infrared paths, if already listed
            files2: visible paths, if already listed
            data_path: directory with ir/ and vi/, used when the lists are omitted
        """
        self.transform = transforms_
        
        if files1 is not None and files2 is not None:
            self.files1 = files1
            self.files2 = files2
        elif data_path is not None:
            # Read a folder that contains ir/ and vi/.
            self.files1 = natsorted(glob.glob(data_path + "/ir/*"))
            self.files2 = natsorted(glob.glob(data_path + "/vi/*"))
        else:
            # Default to the MSRS training folder.
            self.files1 = natsorted(glob.glob(TRAIN_PATH + "/ir/*"))
            self.files2 = natsorted(glob.glob(TRAIN_PATH + "/vi/*"))

        self.length = min(len(self.files1), len(self.files2))

    def __getitem__(self, index):

        index = index % self.length
        image_ir = Image.open(self.files1[index]).convert('L')
        image_vi = Image.open(self.files2[index]).convert('RGB')
        image_ir = np.array(image_ir)
        image_vi = np.array(image_vi)
        
        # ToTensorV2 does not scale to [0, 1], so divide by 255 here.
        image_ir = image_ir.astype(np.float32) / 255.0
        image_vi = image_vi.astype(np.float32) / 255.0
        
        augmented = self.transform(image=image_vi, image_ir=image_ir)
        vi_tensor = augmented["image"]       # (3, H, W), range [0, 1]
        ir_tensor = augmented["image_ir"]    # (1, H, W), range [0, 1]
        return ir_tensor, vi_tensor


    def __len__(self):
        return min(len(self.files1), len(self.files2))


# Train augmentation. The same flip and crop are applied to both images.
train_transform = A.Compose(
    [
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomCrop(height=480, width=480),
        ToTensorV2(),
    ],
    additional_targets={
        "image_ir": "image",
    },
)

val_transform = A.Compose(
    [
        ToTensorV2(),
    ],
    additional_targets={
        "image_ir": "image",
    },
)


def get_train_val_datasets():
    """Split the MSRS training folder into train and validation sets."""
    # Collect paired paths.
    all_files1 = natsorted(glob.glob(TRAIN_PATH + "/ir/*"))
    all_files2 = natsorted(glob.glob(TRAIN_PATH + "/vi/*"))
    
    # Keep the two lists the same length.
    min_len = min(len(all_files1), len(all_files2))
    all_files1 = all_files1[:min_len]
    all_files2 = all_files2[:min_len]
    
    # Shuffle with a fixed seed so the split is reproducible.
    indices = list(range(min_len))
    random.seed(RANDOM_SEED)
    random.shuffle(indices)
    
    # Hold out the first VAL_RATIO fraction after the shuffle.
    val_size = int(min_len * VAL_RATIO)
    train_indices = indices[val_size:]
    val_indices = indices[:val_size]
    
    # Build the two datasets.
    train_files1 = [all_files1[i] for i in train_indices]
    train_files2 = [all_files2[i] for i in train_indices]
    val_files1 = [all_files1[i] for i in val_indices]
    val_files2 = [all_files2[i] for i in val_indices]
    
    train_dataset = Hinet_Dataset(
        transforms_=train_transform,
        files1=train_files1,
        files2=train_files2,
    )
    val_dataset = Hinet_Dataset(
        transforms_=val_transform,
        files1=val_files1,
        files2=val_files2
    )
    
    return train_dataset, val_dataset


# Training loaders use the MSRS train/val split.
train_dataset, val_dataset = get_train_val_datasets()

g = torch.Generator()
g.manual_seed(RANDOM_SEED)

trainloader = DataLoader(
    train_dataset,
    batch_size=TRAIN_BATCH_SIZE,
    shuffle=True,
    pin_memory=True,
    num_workers=NUM_WORKERS,
    worker_init_fn=seed_worker,
    generator=g,
    drop_last=True,
)

valloader = DataLoader(
    val_dataset,
    batch_size=1,
    shuffle=False,
    pin_memory=True,
    num_workers=NUM_WORKERS,
    worker_init_fn=seed_worker,
    generator=g,
    drop_last=False,
)

# The test loader reads the MSRS test folder.
testloader = DataLoader(
    Hinet_Dataset(transforms_=val_transform, data_path=TEST_PATH),
    batch_size=1,
    shuffle=False,
    pin_memory=True,
    num_workers=NUM_WORKERS,
    worker_init_fn=seed_worker,
    generator=g,
    drop_last=False,
)


if __name__ == "__main__":
    print("=" * 60)
    print("Dataset")
    print("=" * 60)
    print(f"Validation ratio: {VAL_RATIO * 100:.1f}%")
    print(f"Random seed: {RANDOM_SEED}")
    print()
    test_dataset = Hinet_Dataset(transforms_=val_transform, data_path=TEST_PATH)

    print(f"Train size: {len(train_dataset)}")
    print(f"Val size: {len(val_dataset)}")
    print(f"Test size: {len(test_dataset)}")
    print()

    print("Loading one batch...")
    for ir, vi in trainloader:
        print(f"Train batch - IR shape: {ir.shape}, VI shape: {vi.shape}")
        break

    for ir, vi in valloader:
        print(f"Val batch - IR shape: {ir.shape}, VI shape: {vi.shape}")
        break

    for ir, vi in testloader:
        print(f"Test batch - IR shape: {ir.shape}, VI shape: {vi.shape}")
        break
    print("=" * 60)