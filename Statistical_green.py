import cv2
import numpy as np
import matplotlib.pyplot as plt


def Statistical_Green(img):
    # Load image and extract green channel
    green = img[:, :, 1].astype(np.float32)

    # Compute mean and std of green
    mean_val = np.mean(green)
    std_val = np.std(green)

    # Normalize (z-score) and then reconstruct using same mean/std
    green_normalized = (green - mean_val) / std_val
    green_reconstructed = (green_normalized * std_val) + mean_val

    # Clip and convert to uint8
    green_reconstructed = np.clip(green_reconstructed, 0, 255).astype(np.uint8)

    # Resize to 230x230 if needed
    green_reconstructed = cv2.resize(green_reconstructed, (230, 230))

    return green_reconstructed # 230,230
