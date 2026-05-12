from pathlib import Path
import yaml
import numpy as np

def xyxy_to_yolo_xywh(x1, y1, x2, y2, image_width, image_height):
    """Convert pixel xyxy box to normalized YOLO xywh format."""
    xc = ((x1 + x2) / 2) / image_width
    yc = ((y1 + y2) / 2) / image_height
    w = (x2 - x1) / image_width
    h = (y2 - y1) / image_height
    return float(xc), float(yc), float(w), float(h)

def yolo_xywh_to_xyxy(xc, yc, w, h, image_width, image_height):
    """Convert normalized YOLO xywh to pixel xyxy format."""
    x1 = (xc - w/2) * image_width
    y1 = (yc - h/2) * image_height
    x2 = (xc + w/2) * image_width
    y2 = (yc + h/2) * image_height
    return float(x1), float(y1), float(x2), float(y2)

def rewrite_yolo_yaml_absolute(yaml_path, dataset_root, output_path=None):
    """Rewrite a YOLO dataset YAML so that `path` is absolute."""
    yaml_path = Path(yaml_path)
    dataset_root = Path(dataset_root).resolve()
    if output_path is None:
        output_path = yaml_path
    text = yaml_path.read_text()
    lines = []
    for line in text.splitlines():
        if line.startswith("path:"):
            lines.append(f"path: {dataset_root.as_posix()}")
        else:
            lines.append(line)
    Path(output_path).write_text("\n".join(lines) + "\n")
    return Path(output_path)
