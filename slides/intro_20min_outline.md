# Exercise 3 intro slides — 20 minutes

## Slide 1 — Exercise 3: CNNs and YOLO in practice
- convolution kernels
- small CNN from scratch
- YOLO labels, inference, fine-tuning
- not state-of-the-art performance
- focus: mechanism and workflow

## Slide 2 — Convolution as local filtering
- kernel slides over image
- each output pixel from local patch
- fixed filters first
- trainable filters later

## Slide 3 — CNN building blocks
- convolution
- activation
- pooling
- feature maps
- classifier head

## Slide 4 — Why train a CNN from scratch here?
- small dataset
- understand tensors and training
- not meant for deployment
- compare loss and accuracy

## Slide 5 — YOLO in one slide
- detects objects with boxes and classes
- segmentation uses polygons/masks
- pretrained model may not know industrial defects
- fine-tuning requires annotation

## Slide 6 — Notebook workflow
- 01 kernels
- 02 small CNN
- 03 YOLO detection/segmentation
- optional YOLO fine-tuning

## Slide 7 — What to focus on
- what each operation does
- what labels encode
- what compute limits imply
- what would be needed industrially
