"""
Test GroundingDINO detection on a single RGB frame.
Draws bounding boxes and saves annotated image.

Usage:
    python data_process/test_grounding.py \
        --img_path data/different_types/zed_511_1/color/0/0.png \
        --prompt "toy doll.hand" \
        --box_threshold 0.20 \
        --text_threshold 0.15 \
        --out annotated.png
"""

import os
from argparse import ArgumentParser
import cv2
import torch
import numpy as np
from groundingdino.util.inference import load_model, load_image, predict
from torchvision.ops import box_convert

parser = ArgumentParser()
parser.add_argument("--img_path", type=str, required=True)
parser.add_argument("--prompt", type=str, default="toy doll.hand")
parser.add_argument("--box_threshold", type=float, default=0.20)
parser.add_argument("--text_threshold", type=float, default=0.15)
parser.add_argument("--out", type=str, default="annotated.png")
args = parser.parse_args()

GROUNDING_DINO_CONFIG = "./data_process/groundedSAM_checkpoints/GroundingDINO_SwinT_OGC.py"
GROUNDING_DINO_CHECKPOINT = "./data_process/groundedSAM_checkpoints/groundingdino_swint_ogc.pth"

print("Loading model...")
model = load_model(GROUNDING_DINO_CONFIG, GROUNDING_DINO_CHECKPOINT)

print(f"Running detection on: {args.img_path}")
print(f"Prompt: '{args.prompt}'  box_thr={args.box_threshold}  text_thr={args.text_threshold}")

image_source, image = load_image(args.img_path)
boxes, confidences, labels = predict(
    model=model,
    image=image,
    caption=args.prompt,
    box_threshold=args.box_threshold,
    text_threshold=args.text_threshold,
)

print(f"\nDetected {len(boxes)} object(s):")
for label, conf in zip(labels, confidences.tolist()):
    print(f"  {label:20s}  confidence={conf:.3f}")

if len(boxes) == 0:
    print("\nNo detections — try lowering --box_threshold further.")
else:
    # Draw boxes on the original image
    h, w = image_source.shape[:2]
    boxes_px = box_convert(boxes * torch.tensor([w, h, w, h]), "cxcywh", "xyxy").numpy().astype(int)
    img_draw = image_source.copy()
    colors = [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0)]
    for i, (box, label, conf) in enumerate(zip(boxes_px, labels, confidences.tolist())):
        color = colors[i % len(colors)]
        cv2.rectangle(img_draw, (box[0], box[1]), (box[2], box[3]), color, 3)
        text = f"{label} {conf:.2f}"
        cv2.putText(img_draw, text, (box[0], max(box[1] - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
    img_draw = cv2.cvtColor(img_draw, cv2.COLOR_RGB2BGR)
    cv2.imwrite(args.out, img_draw)
    print(f"\nAnnotated image saved to: {args.out}")
