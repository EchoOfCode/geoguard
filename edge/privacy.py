# edge/privacy.py
import numpy as np
import cv2  # needed for any blurring/redaction

def delete_frame_from_memory(frame):
    """Overwrite frame and drop reference (best-effort)."""
    if frame is not None:
        try:
            frame[:, :] = 0
        except Exception:
            pass
    return None

def privatize_features(keypoints, epsilon=0.5, delta=1.0):
    """
    Add Laplace noise to keypoints for simple differential privacy.
    keypoints: Nx3 (x,y,z) in [0,1] from MediaPipe.
    """
    if keypoints is None:
        return None

    keypoints = np.array(keypoints, dtype=np.float32)
    if keypoints.size == 0:
        return keypoints.tolist()

    scale = delta / (epsilon + 1e-6)
    noise = np.random.laplace(0, scale, keypoints.shape)
    keypoints_noisy = np.clip(keypoints + noise, 0.0, 1.0)
    return keypoints_noisy.tolist()
