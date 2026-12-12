"""
Deterministic visual perturbation transforms for evaluating Vision-Language-Action (VLA)
and visuomotor policy robustness under real-world camera degradation:
- Clean (identity)
- Low-light / Overexposure illumination shift (multiplicative brightness scaling)
- Sensor noise (additive Gaussian noise)
- Motion blur (horizontal linear blur simulating camera/arm vibration)
- Partial camera occlusion (rectangular blackout mask covering target area fraction)
"""

from __future__ import annotations

import numpy as np


def apply_visual_perturbation(
    frame_rgb_uint8: np.ndarray,
    mode: str = "none",
    param: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply a controlled visual perturbation to an HxWx3 uint8 RGB frame."""
    if mode in ("none", "clean") or param == 0.0:
        return frame_rgb_uint8

    if rng is None:
        rng = np.random.default_rng(42)

    img = frame_rgb_uint8.astype(np.float32) / 255.0

    if mode == "brightness":
        # param < 1.0 simulates low-light; param > 1.0 simulates overexposure / glare
        out = np.clip(img * float(param), 0.0, 1.0)
    elif mode == "gaussian_noise":
        # param is noise standard deviation in [0, 1] normalized pixel space
        noise = rng.normal(loc=0.0, scale=float(param), size=img.shape).astype(np.float32)
        out = np.clip(img + noise, 0.0, 1.0)
    elif mode == "motion_blur":
        # Horizontal linear motion blur simulating camera/robot vibration (param = kernel width in px)
        k = max(3, int(round(float(param))))
        if k % 2 == 0:
            k += 1
        pad = k // 2
        padded = np.pad(img, ((0, 0), (pad, pad), (0, 0)), mode="edge")
        csum = np.cumsum(padded, axis=1, dtype=np.float32)
        csum = np.concatenate([np.zeros((img.shape[0], 1, img.shape[2]), dtype=np.float32), csum], axis=1)
        out = (csum[:, k : k + img.shape[1], :] - csum[:, : img.shape[1], :]) / float(k)
        out = np.clip(out, 0.0, 1.0)
    elif mode == "random_patch":
        # param is target occluded area fraction (e.g., 0.04 = 4% full-frame / ~10% tabletop)
        out = img.copy()
        h, w = out.shape[:2]
        side_frac = float(np.sqrt(max(0.01, min(0.5, param))))
        ph = max(4, int(round(h * side_frac)))
        pw = max(4, int(round(w * side_frac)))
        y_min, y_max = int(h * 0.15), max(int(h * 0.15) + 1, int(h * 0.85) - ph)
        x_min, x_max = int(w * 0.15), max(int(w * 0.15) + 1, int(w * 0.85) - pw)
        y0 = int(rng.integers(y_min, y_max + 1))
        x0 = int(rng.integers(x_min, x_max + 1))
        out[y0 : y0 + ph, x0 : x0 + pw, :] = 0.0
    else:
        raise ValueError(f"Unsupported perturbation mode: {mode}")

    return (out * 255.0).round().astype(np.uint8)
