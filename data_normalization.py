import torch
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader


train_dir = '/data2/nicoc/faces_dataset/real_vs_fake/real-vs-fake/train'

dataset = ImageFolder(root=train_dir, transform=transforms.ToTensor())

loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=4)

channels_sum = 0.
channels_squared_sum = 0.
num_pixels = 0

# [B, C, H, W] (Batch, Canales, Alto, Ancho)
for data, _ in loader:
    # Sumar a través de las dimensiones de batch, alto y ancho (0, 2, 3)
    # Dejando solo la suma por canal (dim=1)
    channels_sum += torch.sum(data, dim=[0, 2, 3])
    
    # Sumar los cuadrados
    channels_squared_sum += torch.sum(data**2, dim=[0, 2, 3])
    
    # Contar el número total de píxeles (por canal)
    num_pixels += data.size(0) * data.size(2) * data.size(3)

# Calcular la media y desvío estándar
mean = channels_sum / num_pixels
variance = (channels_squared_sum / num_pixels) - mean**2
std = torch.sqrt(variance)

print(f"Dataset Mean (R, G, B): {mean}")
print(f"Dataset Std (R, G, B):  {std}")

means = [mean[0].item(), mean[1].item(), mean[2].item()]
stds = [std[0].item(), std[1].item(), std[2].item()]

print("Means:", means)
print("Stds:", stds)