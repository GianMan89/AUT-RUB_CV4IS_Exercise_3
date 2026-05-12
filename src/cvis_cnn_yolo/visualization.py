from pathlib import Path
import math
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

def load_image(path, mode="L", normalize=True):
    img = Image.open(path).convert(mode)
    arr = np.asarray(img).astype(np.float32)
    if normalize:
        arr = arr / 255.0
    return arr

def show_images(images, titles=None, ncols=None, figsize=(12, 4), cmap="gray", vmin=None, vmax=None):
    if not isinstance(images, (list, tuple)):
        images = [images]
    n = len(images)
    if titles is None:
        titles = [""] * n
    if ncols is None:
        ncols = n
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = np.array(axes).reshape(-1)
    for ax, img, title in zip(axes, images, titles):
        arr = np.asarray(img)
        if arr.ndim == 2:
            ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
        else:
            ax.imshow(np.clip(arr, 0, 1) if arr.dtype.kind == "f" else arr)
        ax.set_title(title)
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")
    plt.tight_layout()
    return fig

def plot_training_history(history, title="Training history"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    epochs = range(1, len(history["train_loss"]) + 1)
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["val_acc"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.suptitle(title)
    plt.tight_layout()
    return fig

def show_batch(images, labels=None, class_names=None, n=8):
    import torch
    if isinstance(images, torch.Tensor):
        imgs = images.detach().cpu()
        if imgs.ndim == 4 and imgs.shape[1] in [1,3]:
            imgs = imgs.permute(0,2,3,1)
        imgs = imgs.numpy()
    else:
        imgs = np.asarray(images)
    n = min(n, len(imgs))
    titles = []
    if labels is not None:
        if hasattr(labels, "detach"):
            labels = labels.detach().cpu().numpy()
        for y in labels[:n]:
            titles.append(class_names[int(y)] if class_names else str(int(y)))
    else:
        titles = [""] * n
    return show_images([imgs[i] for i in range(n)], titles=titles, ncols=min(4,n), figsize=(12, 3*math.ceil(n/4)))

def draw_yolo_boxes_on_image(image_path, labels_path, class_names):
    img = Image.open(image_path).convert("RGB")
    W, H = img.size
    draw = ImageDraw.Draw(img)
    labels_path = Path(labels_path)
    if not labels_path.exists():
        return img
    for line in labels_path.read_text().strip().splitlines():
        if not line.strip():
            continue
        parts = [float(x) for x in line.split()]
        cls = int(parts[0])
        xc, yc, bw, bh = parts[1:5]
        x1 = (xc - bw/2)*W
        y1 = (yc - bh/2)*H
        x2 = (xc + bw/2)*W
        y2 = (yc + bh/2)*H
        draw.rectangle((x1,y1,x2,y2), outline=(255,0,0), width=3)
        draw.text((x1, max(0,y1-12)), class_names[cls], fill=(255,0,0))
    return img

def draw_yolo_segments_on_image(image_path, labels_path, class_names):
    img = Image.open(image_path).convert("RGB")
    W, H = img.size
    overlay = img.copy()
    draw = ImageDraw.Draw(overlay)
    labels_path = Path(labels_path)
    if not labels_path.exists():
        return img
    for line in labels_path.read_text().strip().splitlines():
        if not line.strip():
            continue
        parts = [float(x) for x in line.split()]
        cls = int(parts[0])
        coords = parts[1:]
        pts = []
        for i in range(0, len(coords), 2):
            pts.append((coords[i]*W, coords[i+1]*H))
        if len(pts) >= 3:
            draw.polygon(pts, outline=(255,0,0), fill=(255,0,0))
            draw.text(pts[0], class_names[cls], fill=(255,255,0))
    return Image.blend(img, overlay, 0.35)
