import os
import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from spikingjelly.activation_based import functional


# -----------------------------
# Class names
# -----------------------------
CIFAR10_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

FASHIONMNIST_NAMES = [
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]


# -----------------------------
# Dataset / transforms
# -----------------------------
def build_test_loader(dataset_name: str, data_path: str, input_size: int, batch_size: int, workers: int):
    ds_name = dataset_name.lower()

    if ds_name == "cifar10":
        # NOTE: If your training normalization differs, visualization still works
        # because we use a simple min-max display normalization later.
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2470, 0.2435, 0.2616)

        tfm = transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        ds = datasets.CIFAR10(root=data_path, train=False, download=True, transform=tfm)
        class_names = CIFAR10_NAMES

    elif ds_name in ["fashionmnist", "fashion-mnist", "fmnist"]:
        # FashionMNIST is 1-channel; convert to 3-channel to match ImageNet pretrained conv1
        mean_1 = 0.2860
        std_1 = 0.3530
        mean = (mean_1, mean_1, mean_1)
        std = (std_1, std_1, std_1)

        tfm = transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        ds = datasets.FashionMNIST(root=data_path, train=False, download=True, transform=tfm)
        class_names = FASHIONMNIST_NAMES

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        drop_last=False  # allow last smaller batch; we handle reset properly
    )
    return loader, class_names


# -----------------------------
# Model loading
# -----------------------------
def strip_prefix_if_present(state_dict, prefix="module."):
    if not isinstance(state_dict, dict):
        return state_dict
    keys = list(state_dict.keys())
    if len(keys) == 0:
        return state_dict
    if all(k.startswith(prefix) for k in keys):
        return {k[len(prefix):]: v for k, v in state_dict.items()}
    return state_dict


def load_checkpoint_to_model(model, ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict) and "model" in ckpt:
        sd = ckpt["model"]
    else:
        sd = ckpt
    sd = strip_prefix_if_present(sd, "module.")
    msg = model.load_state_dict(sd, strict=False)
    return msg


def create_spikingresformer(model_name: str, num_classes: int, T: int):
    """
    Requires timm registration. Import local spikingresformer.py to trigger @register_model.
    """
    import timm  # noqa: F401
    import models.spikingresformer  # noqa: F401  (side effect: register_model)

    import timm
    model = timm.create_model(
        model_name,
        pretrained=False,
        num_classes=num_classes,
        T=T
    )
    return model


# -----------------------------
# Inference helpers
# -----------------------------
@torch.no_grad()
def predict_batch(model, images):
    """
    model(images) -> [T, B, num_classes]
    IMPORTANT: reset neuron states after each batch to avoid batch-size mismatch.
    """
    out = model(images)          # [T, B, C]
    logits = out.mean(0)         # [B, C]
    preds = logits.argmax(dim=1) # [B]
    functional.reset_net(model)  # ⭐关键：清空所有神经元状态
    return preds, logits


def denorm_for_show(x: torch.Tensor):
    """
    For display only: min-max normalize each image to [0,1],
    so it looks fine even if training used Normalize().
    """
    x = x.detach().cpu()
    x_min = x.min()
    x_max = x.max()
    if (x_max - x_min) > 1e-6:
        x = (x - x_min) / (x_max - x_min)
    return x


def save_prediction_grid(model, loader, class_names, device, out_path, n=16, title="Predictions"):
    model.eval()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    plt.figure(figsize=(2.6 * cols, 2.9 * rows))
    shown = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        preds, _ = predict_batch(model, images)

        images_cpu = images.cpu()
        labels_cpu = labels.cpu()
        preds_cpu = preds.cpu()

        for i in range(images_cpu.size(0)):
            if shown >= n:
                plt.suptitle(title)
                plt.tight_layout()
                plt.savefig(out_path, dpi=300)
                plt.close()
                return

            img = denorm_for_show(images_cpu[i])     # [C,H,W]
            img = img.permute(1, 2, 0).numpy()       # [H,W,C]

            gt = int(labels_cpu[i].item())
            pr = int(preds_cpu[i].item())

            ax = plt.subplot(rows, cols, shown + 1)
            if img.shape[2] == 1:
                ax.imshow(img[:, :, 0], cmap="gray")
            else:
                ax.imshow(img)

            color = "green" if pr == gt else "red"
            ax.set_title(f"GT: {class_names[gt]}\nPR: {class_names[pr]}", color=color, fontsize=9)
            ax.axis("off")
            shown += 1

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_misclassified_grid(model, loader, class_names, device, out_path, n=16, title="Misclassified"):
    model.eval()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    plt.figure(figsize=(2.6 * cols, 2.9 * rows))
    shown = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        preds, _ = predict_batch(model, images)

        images_cpu = images.cpu()
        labels_cpu = labels.cpu()
        preds_cpu = preds.cpu()

        for i in range(images_cpu.size(0)):
            gt = int(labels_cpu[i].item())
            pr = int(preds_cpu[i].item())
            if pr == gt:
                continue

            img = denorm_for_show(images_cpu[i]).permute(1, 2, 0).numpy()

            ax = plt.subplot(rows, cols, shown + 1)
            if img.shape[2] == 1:
                ax.imshow(img[:, :, 0], cmap="gray")
            else:
                ax.imshow(img)

            ax.set_title(f"GT: {class_names[gt]}\nPR: {class_names[pr]}", color="red", fontsize=9)
            ax.axis("off")

            shown += 1
            if shown >= n:
                plt.suptitle(title)
                plt.tight_layout()
                plt.savefig(out_path, dpi=300)
                plt.close()
                return

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["CIFAR10", "FashionMNIST", "FMNIST"])
    parser.add_argument("--data-path", type=str, required=True, help="Dataset root folder")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint (.pth)")
    parser.add_argument("--model", type=str, default="spikingresformer_s")
    parser.add_argument("--T", type=int, default=4)
    parser.add_argument("--input-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-images", type=int, default=16)
    parser.add_argument("--outdir", type=str, default="figures_vis")
    args = parser.parse_args()

    dataset_norm = args.dataset.lower()
    num_classes = 10  # both CIFAR10 and FashionMNIST

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    loader, class_names = build_test_loader(
        dataset_name=args.dataset,
        data_path=args.data_path,
        input_size=args.input_size,
        batch_size=args.batch_size,
        workers=args.workers
    )

    model = create_spikingresformer(args.model, num_classes=num_classes, T=args.T)
    msg = load_checkpoint_to_model(model, args.ckpt)
    model.to(device)

    print("[INFO] Loaded checkpoint with msg:", msg)
    print("[INFO] Visualizing on:", args.dataset)

    # 1) prediction grid
    pred_path = os.path.join(args.outdir, f"{args.dataset}_pred_grid.png")
    save_prediction_grid(
        model, loader, class_names, device,
        out_path=pred_path,
        n=args.num_images,
        title=f"{args.dataset} Predictions (green=correct, red=wrong)"
    )
    print("[INFO] Saved:", pred_path)

    # 2) misclassified grid
    mis_path = os.path.join(args.outdir, f"{args.dataset}_misclassified.png")
    save_misclassified_grid(
        model, loader, class_names, device,
        out_path=mis_path,
        n=args.num_images,
        title=f"{args.dataset} Misclassified Samples"
    )
    print("[INFO] Saved:", mis_path)

    print("[DONE] All figures saved in:", args.outdir)


if __name__ == "__main__":
    main()
