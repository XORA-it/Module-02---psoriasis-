import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.dataloaders import PsoriasisSegmentationDataset

ds = PsoriasisSegmentationDataset('dataset/splits/train.csv')
print(f'Real samples loaded: {len(ds)}')

img, mask = ds[0]
print(f'Image shape: {img.shape}')
print(f'Mask shape: {mask.shape}')
print(f'Lesion pixels: {int(mask.sum())}')
print('Dataloader working!')