"""Reproduce the notebook split and remove identical training inputs."""

import csv
import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PureWindowsPath

import numpy as np
import torchvision
from PIL import Image, ImageOps
from PIL import __version__ as pillow_version
from torchvision import transforms
from torchvision.models import MobileNet_V3_Large_Weights

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "artifacts" / "0002_model_classes.csv"
PRESET = MobileNet_V3_Large_Weights.IMAGENET1K_V1.transforms()
GEOMETRY = transforms.Compose(
    [
        transforms.Resize(PRESET.resize_size, interpolation=PRESET.interpolation),
        transforms.CenterCrop(PRESET.crop_size),
    ]
)
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SPLIT_HASHES = {
    "train": "b6347aa39b9b502e1b948ccb716c34a57f76ff0d37ca158f9d26fa616225bb80",
    "val": "280a6c44a87aa614488bd3f2d6a2e92f156fbe188cd0b453f2100285a4895b25",
    "test": "d2963d89f692f3c26907f0cd4495119f16882ff33f440ebe31be84c39236ab56",
}


def digest(path: Path) -> str:
    """Return a file checksum without loading the entire cache into RAM."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def manifest_hash(rows):
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def split_dataset(dataset: Path):
    """Verify all 123 labels and recover the original Windows split on any OS."""
    with LABELS.open(encoding="utf-8-sig", newline="") as stream:
        names = [row["name"] for row in csv.DictReader(stream)]
    folders = sorted(p.name for p in dataset.iterdir() if p.is_dir())
    if len(names) != 123 or names != folders:
        raise ValueError("Check dataset root and the ordered class CSV")
    rng = random.Random(42)
    splits = {"train": [], "val": [], "test": []}
    for label in names:
        samples = sorted(
            (
                (p.relative_to(dataset).as_posix(), label)
                for p in (dataset / label).rglob("*")
                if p.suffix.lower() in EXTENSIONS and p.is_file()
            ),
            key=lambda item: PureWindowsPath(item[0]),
        )
        rng.shuffle(samples)
        n = max(1, round(len(samples) * 0.15))
        splits["val"].extend(samples[:n])
        splits["test"].extend(samples[n : 2 * n])
        splits["train"].extend(samples[2 * n :])
    for key, rows in splits.items():
        if manifest_hash(rows) != SPLIT_HASHES[key]:
            raise ValueError(f"{key} split differs from notebooks/mobilenetv3.ipynb")
    return names, splits


def decode(path: Path):
    """Apply the same EXIF, white background and center crop as inference."""
    with Image.open(path) as src:
        image = ImageOps.exif_transpose(src)
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, "white")
            image = Image.alpha_composite(bg, rgba)
        return np.asarray(GEOMETRY(image.convert("RGB")))


def cache_images(dataset: Path, cache: Path, splits):
    """Store uint8 inputs once. Invalidate on file changes or cache damage."""
    cache.mkdir(parents=True, exist_ok=True)
    for key, rows in splits.items():
        path = cache / f"{key}.npy"
        meta = path.with_suffix(".json")
        fingerprint = hashlib.sha256(SPLIT_HASHES[key].encode())
        version = torchvision.__version__.split("+")[0]
        fingerprint.update(f"{pillow_version}|{version}|{PRESET!r}".encode())
        for rel, _ in rows:
            stat = (dataset / rel).stat()
            fingerprint.update(f"{stat.st_size} {stat.st_mtime_ns}\n".encode())
        source = fingerprint.hexdigest()
        if path.is_file() and meta.is_file():
            saved = json.loads(meta.read_text(encoding="utf-8"))
            if saved["source"] == source and saved["sha256"] == digest(path):
                continue
        tmp = path.with_suffix(".tmp")
        images = np.lib.format.open_memmap(
            tmp, mode="w+", dtype=np.uint8, shape=(len(rows), 224, 224, 3)
        )
        with ThreadPoolExecutor(6) as pool:
            for start in range(0, len(rows), 128):
                batch = [dataset / rel for rel, _ in rows[start : start + 128]]
                for idx, image in enumerate(pool.map(decode, batch), start):
                    images[idx] = image
                if start % 4096 == 0:
                    print(
                        f"Preparing {key}: {start + len(batch)}/{len(rows)}", flush=True
                    )
        images.flush()
        del images
        tmp.replace(path)
        info = {"source": source, "sha256": digest(path)}
        meta.write_text(json.dumps(info), encoding="utf-8")
        print(f"Prepared {key}: {info['sha256']}", flush=True)


def prepare(dataset: Path, cache: Path):
    """Keep both holdouts intact. Drop duplicates from train before sampling."""
    names, splits = split_dataset(dataset)
    cache_images(dataset, cache, splits)
    seen = {}
    dropped = []
    result = {}
    summary = {}
    for key in ("val", "test", "train"):
        images = np.load(cache / f"{key}.npy", mmap_mode="r")
        kept, targets, rows = [], [], []
        for i, (rel, label) in enumerate(splits[key]):
            pixels = hashlib.sha256(images[i]).digest()
            if pixels in seen:
                other, orig, orig_label = seen[pixels]
                if key != "train" or label != orig_label:
                    raise ValueError(f"Duplicate in holdouts or label conflict: {rel}")
                dropped.append((rel, other, orig))
                continue
            seen[pixels] = (key, rel, label)
            kept.append(i)
            targets.append(names.index(label))
            rows.append((rel, label))
        if len(set(targets)) != len(names):
            raise ValueError(f"Missing classes in {key}")
        result[key] = (images, np.array(kept), np.array(targets))
        summary[key] = {
            "count": len(rows),
            "manifest_sha256": manifest_hash(rows),
            "original_manifest_sha256": SPLIT_HASHES[key],
        }
    with (cache / "duplicates.csv").open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows([("excluded", "kept_in", "kept"), *dropped])
    print("Split sizes:", {k: v["count"] for k, v in summary.items()}, flush=True)
    return names, result, summary
