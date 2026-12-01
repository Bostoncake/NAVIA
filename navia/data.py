import random
from pathlib import Path

from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.datasets.folder import pil_loader


class ImageNetV2(Dataset):
    def __init__(self, directory, transform):
        self.files = list(Path(directory).glob("**/*.jpeg"))
        self.transform = transform
        if not self.files:
            raise ValueError(f"No matched-frequency ImageNet-V2 images in {directory}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        path = self.files[i]
        return self.transform(pil_loader(path)), int(path.parent.name)


def loader(directory, domain, backbone, batch_size, workers):
    corruption = domain not in {"original", "sketch", "rendition", "v2"}
    siglip = backbone == "siglip"
    size = 378 if siglip else 224
    ops = []
    if not corruption:
        interpolation = transforms.InterpolationMode.BICUBIC if siglip else transforms.InterpolationMode.BILINEAR
        ops.append(transforms.Resize(size * 256 // 224, interpolation=interpolation))
    ops.extend([transforms.CenterCrop(size), transforms.ToTensor(),
                transforms.Normalize([0.5] * 3, [0.5] * 3)])
    transform = transforms.Compose(ops)
    dataset = ImageNetV2(directory, transform) if domain == "v2" else datasets.ImageFolder(directory, transform)
    if domain == "original" or corruption:
        random.shuffle(dataset.samples)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True)
