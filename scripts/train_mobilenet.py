"""Fine-tune MobileNetV3-Large on CUDA and export a portable CPU state_dict."""

import argparse
import csv
import json
import math
import os
import platform
import shutil
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torchvision
from mobilenet_data import LABELS, PRESET, ROOT, digest, prepare
from PIL import __version__ as pillow_version
from torch import nn
from torch.nn import functional as F
from torchvision.models import MobileNet_V3_Large_Weights, mobilenet_v3_large

SEED = 42
EPOCHS = 10
BATCH_SIZE = 80
RECIPES = {
    "v1": (MobileNet_V3_Large_Weights.IMAGENET1K_V1, 1.8e-4, 1e-3),
    "v2": (MobileNet_V3_Large_Weights.IMAGENET1K_V2, 9e-5, 7e-4),
}
WEIGHT_DECAY = 1e-4
MODEL = "mobilenet_v3_large"


def save_json(path, value):
    """Write a complete JSON file even when the process is interrupted."""
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


def augment(x):
    """Flip, zoom, rotate and vary brightness independently on the GPU."""
    n = len(x)
    r = torch.rand(7, n, device=x.device)
    angle = (r[0] - 0.5) * math.radians(24)
    scale = 1 - 0.16 * r[1]
    sign = torch.where(r[2] < 0.5, 1.0, -1.0)
    c, s = angle.cos() * scale, angle.sin() * scale
    dx, dy = (r[3:5] * 2 - 1) * (1 - scale)
    theta = torch.stack((sign * c, -s, dx, sign * s, c, dy), dim=1).view(n, 2, 3)
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="reflection", align_corners=False)
    contrast = (0.85 + r[5] * 0.30).view(n, 1, 1, 1)
    brightness = (r[6] * 0.16 - 0.08).view(n, 1, 1, 1)
    return ((x - 0.5) * contrast + 0.5 + brightness).clamp_(0, 1)


def metrics(logits, targets):
    """Compute global top-k rates and unweighted macro F1 over all classes."""
    n = logits.shape[1]
    order = logits.argsort(dim=1, descending=True, stable=True)[:, :3]
    matches = order.eq(targets[:, None])
    matrix = (
        torch.bincount(targets * n + order[:, 0], minlength=n * n).view(n, n).numpy()
    )
    f1 = 2 * np.diag(matrix) / (matrix.sum(axis=0) + matrix.sum(axis=1))
    stats = {
        "loss": F.cross_entropy(logits, targets).item(),
        "accuracy": matrix.trace().item() / len(targets),
        "top3": matches.any(dim=1).sum().item() / len(targets),
        "macro_f1": float(f1.mean()),
    }
    return stats, matrix, f1


def epoch(model, samples, norm, *, optimizer=None, class_weights=None):
    """Run one epoch. Evaluation uses FP32 and no random transforms."""
    train = optimizer is not None
    model.train(train)
    images, kept, labels = samples
    mean, std = norm
    order = torch.randperm(len(labels)).numpy() if train else np.arange(len(labels))
    output = []
    with torch.set_grad_enabled(train):
        for start in range(0, len(labels), BATCH_SIZE):
            ids = order[start : start + BATCH_SIZE]
            x = torch.from_numpy(images[kept[ids]]).to("cuda", non_blocking=True)
            x = x.permute(0, 3, 1, 2).float().div_(255)
            if train:
                optimizer.zero_grad(set_to_none=True)
                y = torch.from_numpy(labels[ids]).to("cuda", non_blocking=True)
                x = augment(x)
            x = x.sub_(mean).div_(std).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=train):
                logits = model(x)
                if train:
                    loss = F.cross_entropy(logits, y, weight=class_weights)
            if train:
                loss.backward()
                optimizer.step()
                if start % (50 * BATCH_SIZE) == 0:
                    print(
                        f"  {start + len(ids)}/{len(labels)}, loss {loss.item():.4f}",
                        flush=True,
                    )
            output.append(logits.detach().float())
    logits = torch.cat(output).cpu()
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite model outputs")
    return metrics(logits, torch.from_numpy(labels[order]))


def save_best(model, path):
    """Atomically store only CPU parameters and buffers after strict reload."""
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    if state["classifier.3.weight"].shape != (123, 1280):
        raise ValueError("Unexpected MobileNet classifier")
    if not all(torch.isfinite(t).all() for t in state.values()):
        raise FloatingPointError("Non-finite weights")
    tmp = path.with_suffix(".pt.tmp")
    torch.save(state, tmp)
    with torch.random.fork_rng(devices=[]):
        check = mobilenet_v3_large(weights=None, num_classes=123)
        check.load_state_dict(
            torch.load(tmp, map_location="cpu", weights_only=True), strict=True
        )
    tmp.replace(path)


def write_report(folder, names, matrix, f1):
    with (folder / "test_by_class.csv").open("w", newline="", encoding="utf-8") as f:
        rows = csv.writer(f)
        rows.writerow(["name", "test_count", "correct", "f1"])
        for i, label in enumerate(names):
            rows.writerow([label, matrix[i].sum(), matrix[i, i], f1[i]])
    with (folder / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        rows = csv.writer(f)
        rows.writerow(["true/predicted", *names])
        rows.writerows([label, *row] for label, row in zip(names, matrix, strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    parser.add_argument("--cache", type=Path, default=ROOT / "runs" / "mobilenet-cache")
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "mobilenet")
    parser.add_argument("--recipe", choices=RECIPES, default="v2")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires CUDA with BF16. Check the uv GPU group.")
    if (args.out / "history.json").exists():
        raise FileExistsError("Choose a fresh --out directory for a new run")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    env = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "pillow": pillow_version,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability()),
    }
    print(env, flush=True)
    names, data, splits = prepare(args.dataset, args.cache)
    if LABELS.resolve() != (args.out / LABELS.name).resolve():
        shutil.copyfile(LABELS, args.out / LABELS.name)
    shutil.copyfile(args.cache / "duplicates.csv", args.out / "duplicates.csv")
    weights, backbone_lr, head_lr = RECIPES[args.recipe]
    model = mobilenet_v3_large(weights=weights)
    head = nn.Linear(model.classifier[-1].in_features, len(names))
    model.classifier[-1] = head
    model.to("cuda", memory_format=torch.channels_last)
    head_ids = {id(p) for p in head.parameters()}
    base = [p for p in model.parameters() if id(p) not in head_ids]
    opt = torch.optim.AdamW(
        [
            {"params": base, "lr": backbone_lr},
            {"params": head.parameters(), "lr": head_lr},
        ],
        weight_decay=WEIGHT_DECAY,
        fused=True,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    counts = torch.tensor(np.bincount(data["train"][2]), device="cuda").float()
    class_weights = (counts.mean() / counts).pow(0.35).clamp(max=2.5)
    norm = tuple(
        torch.tensor(v, device="cuda").view(1, 3, 1, 1)
        for v in (PRESET.mean, PRESET.std)
    )
    path = args.out / f"{MODEL}.pt"
    history = []
    best = (-1, -1)
    for number in range(1, EPOCHS + 1):
        start = time.perf_counter()
        train, _, _ = epoch(
            model, data["train"], norm, optimizer=opt, class_weights=class_weights
        )
        val, _, _ = epoch(model, data["val"], norm)
        row = {
            "epoch": number,
            "train": train,
            "val": val,
            "lr": schedule.get_last_lr(),
            "seconds": time.perf_counter() - start,
        }
        history.append(row)
        score = (val["macro_f1"], val["accuracy"])
        if score > best:
            save_best(model, path)
            best, winner = score, row
        save_json(args.out / "history.json", history)
        print(f"Epoch {number}/{EPOCHS}: {row}", flush=True)
        schedule.step()
    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True), strict=True
    )
    # Match the CPU reference on close predictions by disabling TF32 for test.
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    test, matrix, f1 = epoch(model, data["test"], norm)
    write_report(args.out, names, matrix, f1)
    report = {
        "model_name": "MobileNet-v3-Large",
        "architecture": MODEL,
        "weights_sha256": digest(path),
        "classes_sha256": digest(LABELS),
        "num_classes": len(names),
        "parameters": sum(p.numel() for p in model.parameters()),
        "preprocess": {
            "weights": "IMAGENET1K_V1",
            "exif_transpose": True,
            "background": "white",
            "mode": "RGB",
            "interpolation": "bilinear",
            "resize_short_edge": PRESET.resize_size[0],
            "center_crop": PRESET.crop_size[0],
            "mean": PRESET.mean,
            "std": PRESET.std,
        },
        "split": splits,
        "environment": env,
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "precision": "BF16 AMP train, CUDA default validation, IEEE FP32 test",
        "optimizer": "AdamW",
        "initialization": weights.name,
        "backbone_lr": backbone_lr,
        "head_lr": head_lr,
        "weight_decay": WEIGHT_DECAY,
        "scheduler": "CosineAnnealingLR",
        "criterion": "weighted cross entropy, min(2.5, (mean_count / count)^0.35)",
        "selection": "max validation macro_f1, then validation accuracy",
        "best_epoch": winner["epoch"],
        "validation": winner["val"],
        "test": test,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / (1024**2),
    }
    save_json(args.out / f"{MODEL}.json", report)
    print(f"Best epoch {winner['epoch']}, test: {test}", flush=True)


if __name__ == "__main__":
    main()
