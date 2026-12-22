# Pixel metrics from MemoBench, Copyright (c) 2026 Haoyu Chen, MIT.
# See MemoBench-LICENSE.md and README.md for the precise source.
import cv2
import numpy as np

def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    if mse < 1e-10:
        return 99.0
    return float(10.0 * np.log10(255.0 ** 2 / mse))


def _ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    """Single-channel SSIM, no external deps."""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    mu_a = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(b, (11, 11), 1.5)
    mu_a2, mu_b2, mu_ab = mu_a ** 2, mu_b ** 2, mu_a * mu_b
    sig_a2 = cv2.GaussianBlur(a ** 2, (11, 11), 1.5) - mu_a2
    sig_b2 = cv2.GaussianBlur(b ** 2, (11, 11), 1.5) - mu_b2
    sig_ab = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu_ab
    num = (2 * mu_ab + C1) * (2 * sig_ab + C2)
    den = (mu_a2 + mu_b2 + C1) * (sig_a2 + sig_b2 + C2)
    return float(np.mean(num / (den + 1e-8)))


