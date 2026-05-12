# CV4IS Exercise 3 — CNN Fundamentals and YOLO

This repository contains a Jupyter/Binder exercise for the lecture
**CNNs, YOLO, and Defensible Industrial Baselines** in the course
**Computer Vision for Industrial Systems**.

The exercise is designed for a 90-minute supervised session plus optional extensions.

## Learning goals

Students will:

1. understand how convolutional kernels respond to image structures,
2. implement simple convolution-like filtering manually,
3. build and train a small CNN from scratch in PyTorch,
4. understand YOLO bounding-box and segmentation label formats,
5. run YOLO out of the box,
6. optionally fine-tune a small YOLO detector or segmenter on a tiny industrial-like dataset.

The exercise is intentionally not about state-of-the-art performance.
It is about understanding core mechanisms and workflows.

## Notebooks

| Notebook | Role |
|---|---|
| `notebooks/01_convolution_kernels_student.ipynb` | manual kernels and feature maps |
| `notebooks/02_cnn_from_scratch_student.ipynb` | small CNN from scratch |
| `notebooks/03_yolo_detection_segmentation_student.ipynb` | YOLO labels, inference, optional fine-tuning |
| `notebooks/solutions/01_convolution_kernels_solution.ipynb` | teacher solution |
| `notebooks/solutions/02_cnn_from_scratch_solution.ipynb` | teacher solution |
| `notebooks/solutions/03_yolo_detection_segmentation_solution.ipynb` | teacher solution |

## Data

The repository includes self-contained generated industrial-like data:

- simple edges and shapes for convolution kernels,
- industrial-like surfaces for image classification,
- YOLO detection labels,
- YOLO segmentation labels.

The datasets are intentionally small to keep Binder usable.

## Binder note

YOLO model weights may be downloaded on first use if students enable YOLO inference or training.
The YOLO training cells are disabled by default with flags such as:

```python
RUN_YOLO_DET_TRAINING = False
```

Set to `True` only if time and compute allow.

## Suggested flow

| Time | Activity |
|---:|---|
| 0–20 min | Instructor intro: CNN intuition, YOLO, exercise goals |
| 20–40 min | Notebook 1: convolution kernels |
| 40–65 min | Notebook 2: CNN from scratch |
| 65–90 min | Notebook 3: YOLO labels and optional inference |
| optional | YOLO fine-tuning demo / homework extension |

## Industrial caveat

The images are industrial-like generated teaching images, not a certified industrial benchmark.
The purpose is technical understanding. For real project work, a representative industrial dataset and valid split strategy are still required.
