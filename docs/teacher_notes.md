# Teacher notes — Exercise 3

## Exercise purpose

This exercise fills the conceptual gap between transfer-learning use and model architecture intuition.

Students should understand:

- a convolution is a local filter operation,
- CNN feature maps are learned filter responses,
- a small CNN can be trained from scratch,
- YOLO labels encode boxes or polygons,
- YOLO fine-tuning is possible but annotation-heavy and compute-sensitive.

## Recommended delivery

### First 20 minutes
Use the slide intro:
- What is a convolution?
- What is a CNN block?
- Why pooling/downsampling?
- What is a YOLO detector?
- What will students do in notebooks?

### Practical part
1. Notebook 1 for everyone.
2. Notebook 2 for everyone if time allows.
3. Notebook 3: at least label-format and visualization tasks.
4. YOLO training as optional demo or homework.

## Common student difficulties

- Confusing convolution kernel with learned CNN layer.
- Forgetting tensor shape: batch, channel, height, width.
- Confusing detection boxes with segmentation masks.
- Expecting COCO-pretrained YOLO to detect industrial defects out of the box.
- Overinterpreting results from tiny generated datasets.

## Discussion questions

1. Why does a Sobel filter respond to background edges as well as defect edges?
2. What does a CNN learn that fixed filters do not?
3. Why is YOLO annotation more expensive than image classification annotation?
4. Why is a tiny fine-tuned YOLO result not an industrially defensible result?
5. What data, labels, and validation protocol would be needed for real deployment?
