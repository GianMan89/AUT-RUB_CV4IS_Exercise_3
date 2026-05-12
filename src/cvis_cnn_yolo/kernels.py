import numpy as np
import torch
import torch.nn.functional as F

KERNELS = {
    "identity": np.array([[0,0,0],[0,1,0],[0,0,0]], dtype=np.float32),
    "box_blur": np.ones((3,3), dtype=np.float32) / 9.0,
    "sharpen": np.array([[0,-1,0],[-1,5,-1],[0,-1,0]], dtype=np.float32),
    "sobel_x": np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float32),
    "sobel_y": np.array([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=np.float32),
    "laplacian": np.array([[0,1,0],[1,-4,1],[0,1,0]], dtype=np.float32),
}

def normalize_for_display(x):
    x = np.asarray(x, dtype=np.float32)
    mn, mx = float(x.min()), float(x.max())
    if mx - mn < 1e-12:
        return np.zeros_like(x)
    return (x - mn) / (mx - mn)

def conv2d_torch(image, kernel, padding=1):
    """Apply a single 2D kernel to a single grayscale image using torch conv2d."""
    img_t = torch.tensor(image, dtype=torch.float32)[None, None, :, :]
    ker_t = torch.tensor(kernel, dtype=torch.float32)[None, None, :, :]
    out = F.conv2d(img_t, ker_t, padding=padding)
    return out[0,0].detach().cpu().numpy()
