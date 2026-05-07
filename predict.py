"""Predict the class of an input image using a trained checkpoint."""

import argparse
import json

import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms

from train import ARCHITECTURES, build_model


def get_args():
    parser = argparse.ArgumentParser(description="Predict image class")
    parser.add_argument("input", help="Path to input image")
    parser.add_argument("checkpoint", help="Path to model checkpoint")
    parser.add_argument("--top_k", type=int, default=5, help="Return top K predictions")
    parser.add_argument("--category_names", help="Path to JSON file mapping categories to names")
    parser.add_argument("--gpu", action="store_true", help="Use GPU for inference")
    return parser.parse_args()


def load_checkpoint(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    arch = checkpoint["arch"]
    model = build_model(arch, checkpoint["hidden_units"])
    model.load_state_dict(checkpoint["state_dict"])
    model.class_to_idx = checkpoint["class_to_idx"]
    return model


def process_image(image_path):
    """Scale, crop, and normalize a PIL image for a PyTorch model."""
    pil_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    image = Image.open(image_path).convert("RGB")
    return pil_transform(image)


def predict(image_path, checkpoint_path, top_k=5, device="cpu"):
    """Return the top K predicted classes and their probabilities."""
    model = load_checkpoint(checkpoint_path)
    model.to(device)
    model.eval()

    img_tensor = process_image(image_path).unsqueeze(0).to(device)

    with torch.no_grad():
        log_ps = model(img_tensor)

    ps = torch.exp(log_ps)
    top_p, top_idx = ps.topk(top_k, dim=1)
    top_p = top_p.squeeze().tolist()
    top_idx = top_idx.squeeze().tolist()

    if isinstance(top_p, float):  # top_k == 1 edge case
        top_p, top_idx = [top_p], [top_idx]

    idx_to_class = {v: k for k, v in model.class_to_idx.items()}
    top_classes = [idx_to_class[i] for i in top_idx]

    return top_p, top_classes


def main():
    args = get_args()
    device = torch.device("cuda" if args.gpu and torch.cuda.is_available() else "cpu")

    probs, classes = predict(args.input, args.checkpoint, args.top_k, device)

    if args.category_names:
        with open(args.category_names) as f:
            cat_to_name = json.load(f)
        class_names = [cat_to_name.get(c, c) for c in classes]
    else:
        class_names = classes

    print(f"\nTop {args.top_k} predictions:")
    for name, prob in zip(class_names, probs):
        print(f"  {name:<30} {prob * 100:6.2f}%")


if __name__ == "__main__":
    main()
