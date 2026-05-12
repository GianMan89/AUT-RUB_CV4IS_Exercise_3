from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class IndustrialShapesDataset(Dataset):
    """Small image classification dataset with industrial-like classes."""
    def __init__(self, root, split="train", image_size=64, augment=False):
        self.root = Path(root)
        self.split = split
        self.image_size = image_size
        self.augment = augment
        self.split_dir = self.root / split
        self.class_names = sorted([p.name for p in self.split_dir.iterdir() if p.is_dir()])
        self.class_to_idx = {c:i for i,c in enumerate(self.class_names)}
        self.samples = []
        for c in self.class_names:
            for p in sorted((self.split_dir/c).glob("*.png")):
                self.samples.append((p, self.class_to_idx[c]))
        base = [
            transforms.Resize((image_size, image_size)),
        ]
        if augment and split == "train":
            base += [
                transforms.RandomRotation(8),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
            ]
        base += [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.25,0.25,0.25]),
        ]
        self.transform = transforms.Compose(base)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, y = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), torch.tensor(y, dtype=torch.long)

def make_classification_loaders(root, image_size=64, batch_size=32, augment=True, num_workers=0):
    train_ds = IndustrialShapesDataset(root, "train", image_size=image_size, augment=augment)
    val_ds = IndustrialShapesDataset(root, "val", image_size=image_size, augment=False)
    test_ds = IndustrialShapesDataset(root, "test", image_size=image_size, augment=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader, train_ds.class_names
