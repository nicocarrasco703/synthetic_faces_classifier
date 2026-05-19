import os
from torch.utils.data import Dataset
import random
from PIL import Image

RANDOM_SEED = 100


class RealFakeDataset(Dataset):
    def __init__(self, root_dir, transform=None, n_samples=None, shuffle=False, random_seed=RANDOM_SEED):
        self.data = []
        self.transform = transform
        classes = ["fake", "real"]
        for label, cls in enumerate(classes):
            cls_dir = os.path.join(root_dir, cls)
            for img_name in os.listdir(cls_dir):
                img_path = os.path.join(cls_dir, img_name)
                self.data.append((img_path, label))
        if n_samples:
            if shuffle:
                random.seed(random_seed)
                random.shuffle(self.data)
            self.data = self.data[:n_samples]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_path, label = self.data[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label