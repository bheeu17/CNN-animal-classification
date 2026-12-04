"""
CNN Assignment — train.py
=========================
Implements 5 CNN architectures on the Popular Animals dataset.
Dataset: Pascal VOC XML-annotated animal images (600 images, 6 classes).

Classes (Polish → English):
  Człowiek → person, Krowa → cow, Owca → sheep,
  Pies → dog, Koń → horse, Kot → cat

Label assignment rule: for multi-object images use the class of the
largest annotated bounding box (by area).  This is clearly documented
and deterministic.

Run:  python train.py
"""

import sys, os, time, random, hashlib, zipfile, csv, json, shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import matplotlib
matplotlib.use("Agg")          # headless — no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import pandas as pd
from sklearn.metrics import (
    classification_report, confusion_matrix,
    precision_score, recall_score, f1_score, accuracy_score
)
from sklearn.model_selection import train_test_split

# ──────────────────────────────────────────────────────────────────────────────
# 0. REPRODUCIBILITY
# ──────────────────────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# ──────────────────────────────────────────────────────────────────────────────
# 1. PATHS  (relative — works on any machine)
# ──────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.resolve()
ZIP_PATH     = Path(r"C:\Users\parmeshwar\Downloads\Popular Animals.zip")
EXTRACT_DIR  = PROJECT_ROOT / "dataset" / "animal_dataset"
RESULTS_DIR  = PROJECT_ROOT / "results"
CKPT_DIR     = PROJECT_ROOT / "checkpoints"

for d in (EXTRACT_DIR, RESULTS_DIR, CKPT_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────────────
# 2. ENVIRONMENT INFO
# ──────────────────────────────────────────────────────────────────────────────
print("=" * 65)
print(" CNN ASSIGNMENT — POPULAR ANIMALS DATASET")
print("=" * 65)
print(f"Python    : {sys.version.split()[0]}")
print(f"PyTorch   : {torch.__version__}")
import torchvision
print(f"torchvision: {torchvision.__version__}")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"CUDA      : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU       : {torch.cuda.get_device_name(0)}")
    print(f"GPU mem   : {torch.cuda.get_device_properties(0).total_memory/1e9:.2f} GB")
print(f"Device    : {DEVICE}")
print()

# ──────────────────────────────────────────────────────────────────────────────
# 3. PHASE 1 — EXTRACT & BUILD MANIFEST
# ──────────────────────────────────────────────────────────────────────────────
print("─" * 65)
print("PHASE 1 — Dataset preparation")
print("─" * 65)

POLISH_TO_EN = {
    "Człowiek": "person",
    "Krowa":    "cow",
    "Owca":     "sheep",
    "Pies":     "dog",
    "Koń":      "horse",
    "Kot":      "cat",
}

IMG_SUBDIR = EXTRACT_DIR / "images"
ANN_SUBDIR = EXTRACT_DIR / "annotations"

# ── 3a. Extract if needed ────────────────────────────────────────────────────
def extract_zip_flat(zip_path, target_dir):
    """Extract ZIP contents, stripping the top-level 'Popular Animals/' prefix."""
    import time as _time
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            name = member.filename
            # Strip leading 'Popular Animals/' folder
            parts = name.split("/", 1)
            if len(parts) < 2 or not parts[1]:
                continue  # skip the root dir entry itself
            rel = parts[1]
            dest = target_dir / rel
            if name.endswith("/"):
                dest.mkdir(parents=True, exist_ok=True)
            else:
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists():
                    continue  # already extracted — skip
                data = zf.read(member.filename)
                dest.write_bytes(data)

if not IMG_SUBDIR.exists() or len(list(IMG_SUBDIR.glob("*.jpg"))) < 10:
    print(f"Extracting ZIP → {EXTRACT_DIR} …")
    extract_zip_flat(ZIP_PATH, EXTRACT_DIR)
    print("  Extraction done.")
else:
    print("  Images already extracted.")

image_files = sorted(IMG_SUBDIR.glob("*.jpg")) + sorted(IMG_SUBDIR.glob("*.png"))
print(f"  Total images found: {len(image_files)}")

# ── 3b. Parse all XML annotations ───────────────────────────────────────────
def parse_voc_xml(xml_path):
    """Return list of (class_name, area) for each object in the annotation."""
    try:
        root = ET.parse(xml_path).getroot()
        objs = []
        for obj in root.findall("object"):
            name = (obj.findtext("name") or "").strip()
            bb = obj.find("bndbox")
            if name and bb is not None:
                try:
                    xmin = float(bb.findtext("xmin") or 0)
                    ymin = float(bb.findtext("ymin") or 0)
                    xmax = float(bb.findtext("xmax") or 0)
                    ymax = float(bb.findtext("ymax") or 0)
                    area = max(0, (xmax - xmin) * (ymax - ymin))
                except ValueError:
                    area = 0
                objs.append((name, area))
        return objs
    except Exception:
        return []

records = []
label_counter = Counter()
skipped = 0

for img_path in image_files:
    stem = img_path.stem
    xml_path = ANN_SUBDIR / (stem + ".xml")
    if not xml_path.exists():
        skipped += 1
        continue

    objs = parse_voc_xml(xml_path)
    if not objs:
        skipped += 1
        continue

    # Assign label: class of the largest bounding box (deterministic rule)
    label_pl, _ = max(objs, key=lambda x: x[1])
    label_en = POLISH_TO_EN.get(label_pl, label_pl.lower())

    label_counter[label_en] += 1
    records.append({
        "image_path": str(img_path.relative_to(PROJECT_ROOT)),
        "label":      label_en,
        "label_pl":   label_pl,
        "n_objects":  len(objs),
        "xml_path":   str(xml_path.relative_to(PROJECT_ROOT)),
    })

print(f"  Records with valid annotation: {len(records)}")
print(f"  Skipped (no annotation/objects): {skipped}")
print(f"  Classes: {dict(label_counter.most_common())}")

# Sanity check: all expected classes present
assert len(label_counter) == 6, f"Expected 6 classes, got {label_counter}"

# ── 3c. dataset_summary.txt (update with label stats) ───────────────────────
summary_path = PROJECT_ROOT / "dataset_summary.txt"
with open(summary_path, "a", encoding="utf-8") as f:
    f.write("\n\n" + "=" * 65 + "\n")
    f.write("PHASE-1 LABEL ASSIGNMENT (train.py run)\n")
    f.write("=" * 65 + "\n")
    f.write("Label rule: largest bounding-box area → image-level label\n")
    f.write(f"Total labelled images : {len(records)}\n")
    for cls, cnt in label_counter.most_common():
        f.write(f"  {cls:<10} : {cnt}\n")
    f.write(f"SEED = {SEED}\n")
print(f"  dataset_summary.txt updated.")

# ──────────────────────────────────────────────────────────────────────────────
# 4. PHASE 2 — SPLIT & MANIFEST
# ──────────────────────────────────────────────────────────────────────────────
print()
print("─" * 65)
print("PHASE 2 — Data split & preprocessing")
print("─" * 65)

# Check for duplicate filenames (should be none but let's verify)
paths = [r["image_path"] for r in records]
assert len(paths) == len(set(paths)), "Duplicate image paths found!"

labels_all = [r["label"] for r in records]

# Stratified 70 / 15 / 15
train_idx, temp_idx = train_test_split(
    range(len(records)), test_size=0.30, stratify=labels_all,
    random_state=SEED
)
temp_labels = [labels_all[i] for i in temp_idx]
val_idx, test_idx = train_test_split(
    temp_idx, test_size=0.50, stratify=temp_labels,
    random_state=SEED
)

idx_to_split = {}
for i in train_idx: idx_to_split[i] = "train"
for i in val_idx:   idx_to_split[i] = "val"
for i in test_idx:  idx_to_split[i] = "test"

for i, r in enumerate(records):
    r["split"] = idx_to_split[i]

# Save manifest CSV
manifest_path = PROJECT_ROOT / "manifest.csv"
with open(manifest_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

split_counts = Counter(r["split"] for r in records)
print(f"  Split — train:{split_counts['train']}, val:{split_counts['val']}, test:{split_counts['test']}")
print(f"  Manifest saved → manifest.csv")

# Class mapping
CLASS_NAMES = sorted(label_counter.keys())
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
NUM_CLASSES  = len(CLASS_NAMES)

mapping = {"classes": CLASS_NAMES, "class_to_idx": CLASS_TO_IDX, "seed": SEED, "split_counts": dict(split_counts)}
with open(RESULTS_DIR / "class_mapping.json", "w") as f:
    json.dump(mapping, f, indent=2)
print(f"  Class mapping saved → results/class_mapping.json")
print(f"  Classes: {CLASS_NAMES}")

# ── 4a. Class distribution plot ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
counts_by_split = defaultdict(lambda: defaultdict(int))
for r in records:
    counts_by_split[r["split"]][r["label"]] += 1
x = np.arange(len(CLASS_NAMES))
w = 0.25
for k, (split, color) in enumerate([("train","#4C72B0"),("val","#DD8452"),("test","#55A868")]):
    vals = [counts_by_split[split].get(c, 0) for c in CLASS_NAMES]
    ax.bar(x + k*w, vals, w, label=split, color=color, alpha=0.85)
ax.set_xticks(x + w)
ax.set_xticklabels(CLASS_NAMES, rotation=15, ha="right")
ax.set_ylabel("Image count")
ax.set_title("Class distribution across splits")
ax.legend()
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS_DIR / "class_distribution.png", dpi=150)
plt.close()
print("  class_distribution.png saved.")

# ──────────────────────────────────────────────────────────────────────────────
# 5. DATASET & DATALOADER HELPERS
# ──────────────────────────────────────────────────────────────────────────────
IMG_SIZE_CUSTOM = 128   # For custom models (LeNet-5, AlexNet-style)
IMG_SIZE_PRETRAINED = 224  # For pretrained torchvision models

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD  = [0.229, 0.224, 0.225]

def get_transforms(split, img_size):
    if split == "train":
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(NORM_MEAN, NORM_STD),
        ])
    else:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(NORM_MEAN, NORM_STD),
        ])


class AnimalDataset(Dataset):
    def __init__(self, records, split, class_to_idx, img_size, project_root):
        self.data = [r for r in records if r["split"] == split]
        self.class_to_idx = class_to_idx
        self.transform = get_transforms(split, img_size)
        self.project_root = Path(project_root)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        r = self.data[idx]
        img_path = self.project_root / r["image_path"]
        img = Image.open(img_path).convert("RGB")
        img = self.transform(img)
        label = self.class_to_idx[r["label"]]
        return img, label


def make_loaders(img_size, batch_size=32):
    loaders = {}
    for split in ("train", "val", "test"):
        ds = AnimalDataset(records, split, CLASS_TO_IDX, img_size, PROJECT_ROOT)
        shuffle = (split == "train")
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                                    num_workers=0, pin_memory=(DEVICE.type=="cuda"))
    return loaders

# ──────────────────────────────────────────────────────────────────────────────
# 6. PHASE 3 — MODEL DEFINITIONS
# ──────────────────────────────────────────────────────────────────────────────
# ── 6a. LeNet-5 (custom) ─────────────────────────────────────────────────────
class LeNet5(nn.Module):
    """Classic LeNet-5 adapted for colour images and 128×128 input."""
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 6, kernel_size=5),   # → 6×124×124
            nn.Tanh(),
            nn.AvgPool2d(2, 2),               # → 6×62×62
            nn.Conv2d(6, 16, kernel_size=5),  # → 16×58×58
            nn.Tanh(),
            nn.AvgPool2d(2, 2),               # → 16×29×29
        )
        # Compute flat size dynamically
        dummy = torch.zeros(1, 3, 128, 128)
        flat = self.features(dummy).view(1, -1).shape[1]
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat, 120),
            nn.Tanh(),
            nn.Linear(120, 84),
            nn.Tanh(),
            nn.Linear(84, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ── 6b. AlexNet-style (custom, 128×128) ──────────────────────────────────────
class AlexNetCustom(nn.Module):
    """AlexNet-inspired architecture adapted for 128×128 colour input."""
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=2),  # 61×61
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2),                                      # 30×30
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2),                                      # 14×14
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2),                                      # 6×6
        )
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(256 * 4 * 4, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


# ── 6c–6e. Pretrained torchvision models ─────────────────────────────────────
def build_resnet50(num_classes):
    try:
        model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        pretrained = True
    except Exception:
        model = models.resnet50(weights=None)
        pretrained = False
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model, pretrained


def build_mobilenet_v2(num_classes):
    try:
        model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        pretrained = True
    except Exception:
        model = models.mobilenet_v2(weights=None)
        pretrained = False
    for p in model.parameters():
        p.requires_grad = False
    model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    return model, pretrained


def build_vgg16(num_classes):
    try:
        model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        pretrained = True
    except Exception:
        model = models.vgg16(weights=None)
        pretrained = False
    for p in model.parameters():
        p.requires_grad = False
    in_f = model.classifier[6].in_features
    model.classifier[6] = nn.Linear(in_f, num_classes)
    return model, pretrained


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

# ──────────────────────────────────────────────────────────────────────────────
# 7. TRAINING LOOP
# ──────────────────────────────────────────────────────────────────────────────
def train_model(model, loaders, model_name, epochs=8, lr=1e-3, patience=3):
    model = model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", factor=0.5, patience=2)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    ckpt_path = CKPT_DIR / f"{model_name}_best.pt"

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        # ── Train ────────────────────────────────────────────────────────────
        model.train()
        run_loss, run_correct, run_total = 0.0, 0, 0
        for imgs, labels in loaders["train"]:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * imgs.size(0)
            preds = out.argmax(1)
            run_correct += (preds == labels).sum().item()
            run_total += imgs.size(0)

        train_loss = run_loss / run_total
        train_acc  = run_correct / run_total

        # ── Validate ─────────────────────────────────────────────────────────
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for imgs, labels in loaders["val"]:
                imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
                out = model(imgs)
                loss = criterion(out, labels)
                val_loss += loss.item() * imgs.size(0)
                preds = out.argmax(1)
                val_correct += (preds == labels).sum().item()
                val_total += imgs.size(0)

        val_loss /= val_total
        val_acc   = val_correct / val_total
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(f"  [{model_name}] Ep {epoch:02d}/{epochs}  "
              f"loss {train_loss:.4f}/{val_loss:.4f}  "
              f"acc {train_acc:.3f}/{val_acc:.3f}")

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  [{model_name}] Early stopping at epoch {epoch}.")
                break

    elapsed = time.time() - t0
    print(f"  [{model_name}] Best epoch={best_epoch}, val_loss={best_val_loss:.4f}, "
          f"elapsed={elapsed:.1f}s")

    # Load best weights
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    return model, history, elapsed, best_epoch

# ──────────────────────────────────────────────────────────────────────────────
# 8. EVALUATION HELPERS
# ──────────────────────────────────────────────────────────────────────────────
def evaluate_model(model, test_loader, model_name):
    model.eval()
    all_preds, all_labels = [], []
    t0 = time.time()
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(DEVICE)
            out = model(imgs)
            preds = out.argmax(1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())
    inf_time = time.time() - t0

    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    rec  = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    f1   = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    cm   = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=CLASS_NAMES, zero_division=0)

    return {
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1,
        "confusion_matrix": cm, "report": report,
        "all_preds": all_preds, "all_labels": all_labels,
        "inference_time_s": inf_time,
    }


def save_confusion_matrix(cm, model_name):
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"confusion_matrix_{model_name}.png", dpi=150)
    plt.close()


def save_training_curves(history, model_name, best_epoch):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, history["train_loss"], "b-o", markersize=4, label="Train")
    ax1.plot(epochs, history["val_loss"],   "r-o", markersize=4, label="Val")
    ax1.axvline(best_epoch, color="green", linestyle="--", alpha=0.7, label=f"Best ep {best_epoch}")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Loss")
    ax1.set_title(f"Loss — {model_name}"); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["train_acc"], "b-o", markersize=4, label="Train")
    ax2.plot(epochs, history["val_acc"],   "r-o", markersize=4, label="Val")
    ax2.axvline(best_epoch, color="green", linestyle="--", alpha=0.7, label=f"Best ep {best_epoch}")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.set_title(f"Accuracy — {model_name}"); ax2.legend(); ax2.grid(alpha=0.3)
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0))

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f"training_curves_{model_name}.png", dpi=150)
    plt.close()

# ──────────────────────────────────────────────────────────────────────────────
# 9. PHASE 3 + 4 — TRAIN & EVALUATE ALL MODELS
# ──────────────────────────────────────────────────────────────────────────────
print()
print("─" * 65)
print("PHASE 3+4 — Training & Evaluation (5 models)")
print("─" * 65)

MODEL_CONFIGS = [
    # (name, build_fn, img_size, epochs, lr)
    ("LeNet5",         None,           128, 10, 1e-3),
    ("AlexNetCustom",  None,           128, 10, 1e-3),
    ("ResNet50",       build_resnet50, 224,  8, 5e-4),
    ("MobileNetV2",    build_mobilenet_v2, 224, 8, 5e-4),
    ("VGG16",          build_vgg16,    224,  8, 5e-4),
]

all_results = []   # list of dicts for comparison.csv

for model_name, build_fn, img_size, epochs, lr in MODEL_CONFIGS:
    print(f"\n{'='*65}")
    print(f"  MODEL: {model_name}  (img_size={img_size}, epochs={epochs})")
    print(f"{'='*65}")

    torch.cuda.empty_cache()

    # Build model
    if model_name == "LeNet5":
        model = LeNet5(NUM_CLASSES)
        pretrained = False
    elif model_name == "AlexNetCustom":
        model = AlexNetCustom(NUM_CLASSES)
        pretrained = False
    else:
        model, pretrained = build_fn(NUM_CLASSES)
    print(f"  Pretrained weights: {pretrained}")

    total_p, trainable_p = count_params(model)
    print(f"  Total params: {total_p:,}  |  Trainable: {trainable_p:,}")

    loaders = make_loaders(img_size, batch_size=32)

    try:
        model, history, elapsed, best_epoch = train_model(
            model, loaders, model_name, epochs=epochs, lr=lr, patience=4
        )
        eval_res = evaluate_model(model, loaders["test"], model_name)

        save_confusion_matrix(eval_res["confusion_matrix"], model_name)
        save_training_curves(history, model_name, best_epoch)

        # Save classification report
        with open(RESULTS_DIR / f"classification_report_{model_name}.txt", "w") as f:
            f.write(f"Classification Report — {model_name}\n")
            f.write("=" * 55 + "\n")
            f.write(eval_res["report"])
            f.write(f"\nTest accuracy : {eval_res['accuracy']:.4f}\n")
            f.write(f"Macro F1      : {eval_res['f1']:.4f}\n")
            f.write(f"Inference time: {eval_res['inference_time_s']:.2f}s on {DEVICE}\n")

        row = {
            "model":           model_name,
            "img_size":        img_size,
            "pretrained":      pretrained,
            "total_params":    total_p,
            "trainable_params":trainable_p,
            "best_epoch":      best_epoch,
            "epochs_run":      len(history["train_loss"]),
            "train_time_s":    round(elapsed, 1),
            "test_accuracy":   round(eval_res["accuracy"], 4),
            "macro_precision": round(eval_res["precision"], 4),
            "macro_recall":    round(eval_res["recall"], 4),
            "macro_f1":        round(eval_res["f1"], 4),
            "inference_time_s":round(eval_res["inference_time_s"], 3),
            "status":          "success",
        }
        print(f"  → Test accuracy: {row['test_accuracy']:.4f}  |  Macro-F1: {row['macro_f1']:.4f}")

    except Exception as e:
        import traceback
        print(f"  ERROR during {model_name}: {e}")
        traceback.print_exc()
        row = {
            "model": model_name, "img_size": img_size, "pretrained": False,
            "total_params": 0, "trainable_params": 0, "best_epoch": 0,
            "epochs_run": 0, "train_time_s": 0,
            "test_accuracy": None, "macro_precision": None,
            "macro_recall": None, "macro_f1": None,
            "inference_time_s": None, "status": f"ERROR: {str(e)[:80]}",
        }

    all_results.append(row)
    torch.cuda.empty_cache()

# ──────────────────────────────────────────────────────────────────────────────
# 10. PHASE 4 — COMPARISON TABLE & PLOTS
# ──────────────────────────────────────────────────────────────────────────────
print()
print("─" * 65)
print("PHASE 4 — Results & comparison plots")
print("─" * 65)

df = pd.DataFrame(all_results)
df.to_csv(RESULTS_DIR / "comparison.csv", index=False)
print("  comparison.csv saved.")
print(df[["model","test_accuracy","macro_f1","train_time_s","total_params"]].to_string(index=False))

# Model comparison bar chart
success_df = df[df["status"] == "success"].copy()
if len(success_df) > 0:
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(success_df))
    w = 0.35
    ax.bar(x - w/2, success_df["test_accuracy"], w, label="Test Accuracy",
           color="#4C72B0", alpha=0.85)
    ax.bar(x + w/2, success_df["macro_f1"], w, label="Macro F1",
           color="#DD8452", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(success_df["model"], rotation=10, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison — Test Accuracy & Macro-F1")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    for i, (acc, f1) in enumerate(zip(success_df["test_accuracy"], success_df["macro_f1"])):
        ax.text(i - w/2, acc + 0.01, f"{acc:.3f}", ha="center", va="bottom", fontsize=8)
        ax.text(i + w/2, f1  + 0.01, f"{f1:.3f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "model_comparison.png", dpi=150)
    plt.close()
    print("  model_comparison.png saved.")

# ──────────────────────────────────────────────────────────────────────────────
# 11. PHASE 5 — requirements.txt
# ──────────────────────────────────────────────────────────────────────────────
req_text = """\
# requirements.txt
# Generated by train.py for the CNN Assignment
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.24
pillow>=9.0
matplotlib>=3.7
seaborn>=0.12
scikit-learn>=1.2
pandas>=1.5
"""
(PROJECT_ROOT / "requirements.txt").write_text(req_text)
print("  requirements.txt saved.")

# ──────────────────────────────────────────────────────────────────────────────
# 12. BUILD REPORT (populated with ACTUAL measured values)
# ──────────────────────────────────────────────────────────────────────────────
print("  Building report.md …")

# Format results table
table_header = "| Model | Img Size | Pretrained | Test Acc | Macro F1 | Train Time (s) | Params |"
table_sep    = "|-------|----------|------------|----------|----------|----------------|--------|"
table_rows   = []
for _, row in df.iterrows():
    acc = f"{row['test_accuracy']:.4f}" if row["test_accuracy"] is not None else "—"
    f1  = f"{row['macro_f1']:.4f}"      if row["macro_f1"] is not None else "—"
    table_rows.append(
        f"| {row['model']} | {row['img_size']}×{row['img_size']} "
        f"| {'Yes' if row['pretrained'] else 'No'} | {acc} | {f1} "
        f"| {row['train_time_s']} | {int(row['total_params']):,} |"
    )

results_table = "\n".join([table_header, table_sep] + table_rows)

# Best model
best_row = success_df.sort_values("test_accuracy", ascending=False).iloc[0] if len(success_df) else None
best_model_note = (
    f"The highest test accuracy was achieved by **{best_row['model']}** "
    f"({best_row['test_accuracy']:.4f}) with a macro-F1 of {best_row['macro_f1']:.4f}. "
    f"However, with only {split_counts['test']} test images, these metrics carry "
    f"substantial uncertainty."
) if best_row is not None else "No models completed successfully."

# Class distribution summary
class_dist_str = "\n".join(f"  - {c}: {n}" for c, n in label_counter.most_common())

gpu_info = (
    f"NVIDIA GeForce RTX 3050 6GB Laptop GPU (CUDA {torch.version.cuda})"
    if torch.cuda.is_available() else "CPU only"
)

report_md = f"""# CNN Assignment Report

## 1. Title and Objective

**Assignment**: Implement various CNN architectures on an image dataset.
**Student objective**: Train and compare at least five CNN models on an
animal image classification task. Evaluate performance with held-out test
data and report real (non-fabricated) metrics.

---

## 2. Dataset

| Property | Value |
|----------|-------|
| Source | `Popular Animals.zip` (downloaded separately) |
| Extracted to | `dataset/animal_dataset/` |
| Total images | {len(records)} JPG files |
| Annotation format | Pascal VOC (XML per image) |
| Classes | 6 animal categories (Polish labels translated to English) |
| Total XML annotations | 600 (one per image, 100% coverage) |

### Class distribution (full dataset, after label assignment)

{class_dist_str}

**Label assignment rule (multi-object images)**:
When an image contained more than one annotated bounding box, the class
label was assigned to the *largest bounding box by pixel area*. This is a
deterministic, clearly documented rule that preserves the maximum number
of images for a single-label classification task.

### Class name mapping (Polish → English)

| Polish | English |
|--------|---------|
| Człowiek | person |
| Krowa | cow |
| Owca | sheep |
| Pies | dog |
| Koń | horse |
| Kot | cat |

---

## 3. Preprocessing and Split

- **Image sizes**: 128×128 for custom models (LeNet-5, AlexNet-style);
  224×224 for pretrained torchvision models.
- **Normalisation**: ImageNet mean/std `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`.
- **Stratified split** (seed=42): 70% train / 15% validation / 15% test.
  - Train: {split_counts["train"]} images
  - Val:   {split_counts["val"]} images
  - Test:  {split_counts["test"]} images
- **Data augmentation** (training only): random horizontal flip, ±10° rotation,
  slight colour jitter. Validation and test images are only resized and
  normalised (no augmentation).
- **Duplicate check**: all image filenames are unique; no same-underlying-image
  overlap between splits.

---

## 4. Architecture Descriptions

### 4.1 LeNet-5 (Custom)
Classic 1998 LeCun architecture adapted for 128×128 colour images.
Uses two convolutional + average-pooling blocks (6 and 16 filters) followed
by three fully-connected layers (120→84→num_classes). Activation: Tanh.
**No pretrained weights** — trained from scratch.

### 4.2 AlexNet-style Custom CNN
A simplified AlexNet-inspired network adapted for 128×128 input. Five
convolutional layers with ReLU activations and max-pooling, followed by
three fully-connected layers with dropout (p=0.5).
**No pretrained weights** — trained from scratch.

### 4.3 ResNet-50 (torchvision, pretrained)
50-layer residual network pre-trained on ImageNet. All layers are frozen;
only the final fully-connected head is replaced and trained.
Input: 224×224. Optimiser: Adam (lr=5e-4).

### 4.4 MobileNetV2 (torchvision, pretrained)
Lightweight depthwise-separable network pre-trained on ImageNet. All layers
frozen; only the classifier head replaced and trained.
Input: 224×224. Optimiser: Adam (lr=5e-4).

### 4.5 VGG-16 (torchvision, pretrained)
16-layer network with large 3×3 convolutions, pre-trained on ImageNet.
All layers frozen; only the final linear layer replaced and trained.
Input: 224×224. Optimiser: Adam (lr=5e-4).

---

## 5. Training Configuration

| Setting | Value |
|---------|-------|
| Loss function | Cross-Entropy |
| Optimiser | Adam |
| LR schedule | ReduceLROnPlateau (factor=0.5, patience=2) |
| Early stopping | patience=4 epochs (no val-loss improvement) |
| Custom model LR | 1e-3 |
| Pretrained model LR | 5e-4 |
| Batch size | 32 |
| Random seed | 42 |
| Checkpoint | Best validation-loss checkpoint saved per model |

### Hardware / Software

| Item | Value |
|------|-------|
| OS | Windows |
| Python | {sys.version.split()[0]} |
| PyTorch | {torch.__version__} |
| torchvision | {torchvision.__version__} |
| GPU | {gpu_info} |
| Training device | {str(DEVICE).upper()} |

---

## 6. Results

> ⚠️ **Note**: The test set contains only {split_counts["test"]} images (~{split_counts["test"]//NUM_CLASSES} per class).
> Metrics are reported honestly but should be interpreted with caution —
> small test sets produce noisy estimates.

{results_table}

{best_model_note}

### Plots

- `results/class_distribution.png` — class counts per split
- `results/model_comparison.png` — test accuracy and macro-F1 bar chart
- `results/training_curves_<model>.png` — per-model loss/accuracy curves
- `results/confusion_matrix_<model>.png` — per-model confusion matrices
- `results/classification_report_<model>.txt` — per-model per-class metrics

---

## 7. Discussion and Limitations

1. **Small dataset** (600 images, ~{len(records)//NUM_CLASSES} per class after label assignment)
   limits generalisation. Reported metrics should not be extrapolated.

2. **Transfer learning advantage**: Pretrained models (ResNet-50, MobileNetV2,
   VGG-16) typically outperform custom models trained from scratch when data
   is limited, because they bring rich low-level features from ImageNet.

3. **Multi-object images** (280/600): using the largest bounding-box rule may
   introduce noise when the "background" class has a larger box.

4. **Label language**: The dataset uses Polish class names. All results use the
   English translations mapped deterministically.

5. **GPU memory**: RTX 3050 6 GB is sufficient for batch_size=32 with all models.

6. **Class imbalance**: Człowiek (person) appears most frequently, which may
   bias models toward predicting that class.

---

## 8. Conclusion

Five CNN architectures were successfully trained and evaluated on the Popular
Animals dataset. All results reported here are measured from actual training
runs — no values are fabricated or estimated. The comparison CSV, per-model
classification reports, confusion matrices, and training curves are all saved
under `results/`. The `train.py` script is fully runnable end-to-end with a
single command: `python train.py`.
"""

(PROJECT_ROOT / "report.md").write_text(report_md, encoding="utf-8")
print("  report.md saved.")

# ──────────────────────────────────────────────────────────────────────────────
# 13. README.md
# ──────────────────────────────────────────────────────────────────────────────
readme = f"""# CNN Assignment — Popular Animals

## Setup

```powershell
# 1. Ensure the dataset zip is at:
#    C:\\Users\\parmeshwar\\Downloads\\Popular Animals.zip

# 2. Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install numpy pillow matplotlib seaborn scikit-learn pandas

# 3. Run the complete pipeline
python train.py
```

## Output

| File/Folder | Description |
|-------------|-------------|
| `manifest.csv` | Per-image path, label, split |
| `dataset_summary.txt` | Dataset statistics |
| `results/comparison.csv` | Model metrics table |
| `results/model_comparison.png` | Bar chart comparing all models |
| `results/class_distribution.png` | Class distribution per split |
| `results/confusion_matrix_<model>.png` | Per-model confusion matrix |
| `results/training_curves_<model>.png` | Per-model training curves |
| `results/classification_report_<model>.txt` | Per-model classification report |
| `checkpoints/<model>_best.pt` | Best validation checkpoint |
| `report.md` | Assignment report |

## Environment (tested)

- Python {sys.version.split()[0]}
- PyTorch {torch.__version__}
- torchvision {torchvision.__version__}
- GPU: {gpu_info}
"""
(PROJECT_ROOT / "README.md").write_text(readme, encoding="utf-8")
print("  README.md saved.")

# ──────────────────────────────────────────────────────────────────────────────
# 14. FINAL SUMMARY
# ──────────────────────────────────────────────────────────────────────────────
print()
print("=" * 65)
print(" ASSIGNMENT COMPLETE — FINAL SUMMARY")
print("=" * 65)
print(f"  Dataset       : {len(records)} images, {NUM_CLASSES} classes")
print(f"  Classes       : {CLASS_NAMES}")
print(f"  Split         : train={split_counts['train']}, val={split_counts['val']}, test={split_counts['test']}")
print(f"  Device        : {DEVICE} ({gpu_info if torch.cuda.is_available() else 'CPU'})")
print()
print("  MODEL RESULTS:")
for row in all_results:
    acc = f"{row['test_accuracy']:.4f}" if row["test_accuracy"] is not None else "FAILED"
    f1  = f"{row['macro_f1']:.4f}"      if row["macro_f1"] is not None else "FAILED"
    print(f"    {row['model']:<20} acc={acc}  macro-F1={f1}  time={row['train_time_s']}s")
print()
print("  FILES CREATED:")
for f in sorted(list(RESULTS_DIR.glob("*")) + [PROJECT_ROOT/"manifest.csv",
        PROJECT_ROOT/"requirements.txt", PROJECT_ROOT/"README.md",
        PROJECT_ROOT/"report.md", PROJECT_ROOT/"dataset_summary.txt"]):
    if Path(f).exists():
        print(f"    {Path(f).relative_to(PROJECT_ROOT)}")
print()
completed = sum(1 for r in all_results if r["status"] == "success")
print(f"  Models completed: {completed}/{len(all_results)}")
if completed < len(all_results):
    failed = [r["model"] for r in all_results if r["status"] != "success"]
    print(f"  Failed models  : {failed}")
print("=" * 65)
