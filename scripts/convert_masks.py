import cv2
import numpy as np
import os

src = r'C:\Users\LOQ\Downloads\2_psoriasis\SegmentationClass'
dst = r'dataset\masks\2_Psoriasis'

os.makedirs(dst, exist_ok=True)
count = 0
for fname in sorted(os.listdir(src)):
    if fname.endswith('.png'):
        img = cv2.imread(os.path.join(src, fname))
        binary = np.where(img[:,:,2] > 127, 255, 0).astype(np.uint8)
        cv2.imwrite(os.path.join(dst, fname), binary)
        print(f'Converted: {fname}')
        count += 1
print(f'Done! {count} masks saved to {dst}')