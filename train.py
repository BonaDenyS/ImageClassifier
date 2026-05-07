"""Train a new network on a dataset and save the model as a checkpoint."""

import argparse
import json
import os

import torch
from torch import nn, optim
from torchvision import datasets, models, transforms


ARCHITECTURES = {
    "vgg16":       (models.vgg16,       models.VGG16_Weights.DEFAULT,       25088),
    "densenet121": (models.densenet121, models.DenseNet121_Weights.DEFAULT, 1024),
    "resnet50":    (models.resnet50,    models.ResNet50_Weights.DEFAULT,    2048),
}


def get_args():
    parser = argparse.ArgumentParser(description="Train an image classifier")
    parser.add_argument("data_dir", help="Path to the dataset directory")
    parser.add_argument("--save_dir", default=".", help="Directory to save checkpoint")
    parser.add_argument(
        "--arch",
        default="vgg16",
        choices=list(ARCHITECTURES.keys()),
        help="Model architecture",
    )
    parser.add_argument("--learning_rate", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--hidden_units", type=int, default=512, help="Hidden units in classifier")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--gpu", action="store_true", help="Use GPU for training")
    return parser.parse_args()


def build_dataloaders(data_dir):
    train_dir = os.path.join(data_dir, "train")
    valid_dir = os.path.join(data_dir, "valid")
    test_dir = os.path.join(data_dir, "test")

    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(30),
        transforms.ToTensor(),
        normalize,
    ])
    eval_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
    valid_dataset = datasets.ImageFolder(valid_dir, transform=eval_transforms)
    test_dataset = datasets.ImageFolder(test_dir, transform=eval_transforms)

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=64, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(valid_dataset, batch_size=64)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64)

    return train_loader, valid_loader, test_loader, train_dataset.class_to_idx


def build_model(arch, hidden_units, num_classes=102):
    model_fn, weights, input_size = ARCHITECTURES[arch]
    model = model_fn(weights=weights)

    for param in model.parameters():
        param.requires_grad = False

    classifier = nn.Sequential(
        nn.Linear(input_size, hidden_units),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(hidden_units, num_classes),
        nn.LogSoftmax(dim=1),
    )

    if arch.startswith("vgg"):
        model.classifier = classifier
    elif arch.startswith("densenet"):
        model.classifier = classifier
    else:  # resnet
        model.fc = classifier

    return model


def train(model, train_loader, valid_loader, epochs, learning_rate, device):
    criterion = nn.NLLLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate,
    )
    model.to(device)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        # Validation pass
        model.eval()
        valid_loss = 0.0
        accuracy = 0

        with torch.no_grad():
            for images, labels in valid_loader:
                images, labels = images.to(device), labels.to(device)
                log_ps = model(images)
                valid_loss += criterion(log_ps, labels).item()
                ps = torch.exp(log_ps)
                top_p, top_class = ps.topk(1, dim=1)
                equals = top_class == labels.view(*top_class.shape)
                accuracy += equals.float().mean().item()

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Train Loss: {running_loss / len(train_loader):.3f} | "
            f"Valid Loss: {valid_loss / len(valid_loader):.3f} | "
            f"Valid Accuracy: {accuracy / len(valid_loader) * 100:.1f}%"
        )

    return optimizer


def test_accuracy(model, test_loader, device):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            ps = torch.exp(model(images))
            _, predicted = ps.topk(1, dim=1)
            equals = predicted == labels.view(*predicted.shape)
            correct += equals.sum().item()
            total += labels.size(0)

    print(f"Test Accuracy: {correct / total * 100:.1f}%")


def save_checkpoint(model, arch, hidden_units, epochs, learning_rate, class_to_idx, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    checkpoint = {
        "arch": arch,
        "hidden_units": hidden_units,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "class_to_idx": class_to_idx,
        "state_dict": model.state_dict(),
    }
    path = os.path.join(save_dir, "checkpoint.pth")
    torch.save(checkpoint, path)
    print(f"Checkpoint saved to {path}")


def main():
    args = get_args()
    device = torch.device("cuda" if args.gpu and torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, valid_loader, test_loader, class_to_idx = build_dataloaders(args.data_dir)
    model = build_model(args.arch, args.hidden_units)
    train(model, train_loader, valid_loader, args.epochs, args.learning_rate, device)
    test_accuracy(model, test_loader, device)
    save_checkpoint(
        model, args.arch, args.hidden_units, args.epochs,
        args.learning_rate, class_to_idx, args.save_dir,
    )


if __name__ == "__main__":
    main()
