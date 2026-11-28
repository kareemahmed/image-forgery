import io
import platform

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageChops
from torch.utils.data import Dataset
from torchvision import models, transforms, datasets

# ---------------- CONFIG ----------------
SEED          = 44
BATCH_SIZE    = 16          # الصور بقت 384 → batch أصغر
DROPOUT       = 0.3
LR            = 1e-4        # LR للـ backbone
HEAD_LR       = 1e-3        # LR أعلى للـ classifier head الجديد
WEIGHT_DECAY  = 1e-2
IMG_SIZE      = 384         # 32 كانت بتمسح أي أثر للتلاعب
ELA_QUALITY   = 90

IS_WINDOWS  = platform.system() == "Windows"
NUM_WORKERS = 2 if IS_WINDOWS else 4
DATASET_DIR = "dataset"
ARCH        = "efficientnet_b0"
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

# 3 streams مكمّلين لبعض بدل 3 نسخ RGB بأحجام مختلفة:
#   rgb : المحتوى الدلالي (مفيد للـ copy-move و splicing الواضح)
#   ela : Error Level Analysis — فروق ضغط JPEG بين المنطقة الأصلية والملصوقة
#   srm : noise residuals (فلاتر SRM ثابتة) — آثار الـ noise/resampling
STREAMS = ["rgb", "ela", "srm"]

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ---------------- FORENSIC TRANSFORMS ----------------
class ELA:
    """بيتحسب على الصورة الأصلية قبل أي resize (الـ resize بيبوّظ الـ ELA)."""
    def __init__(self, quality: int = ELA_QUALITY):
        self.quality = quality

    def __call__(self, img: Image.Image) -> Image.Image:
        img = img.convert("RGB")
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=self.quality)
        buf.seek(0)
        resaved = Image.open(buf).convert("RGB")
        diff = np.asarray(ImageChops.difference(img, resaved), dtype=np.float32)
        mx = diff.max()
        if mx > 0:
            diff = diff * (255.0 / mx)
        return Image.fromarray(np.clip(diff, 0, 255).astype(np.uint8))


class RandomRot90:
    """دوران بمضاعفات 90 — مش بيعمل interpolation فمش بيبوّظ الآثار."""
    def __call__(self, img: Image.Image) -> Image.Image:
        k = np.random.randint(4)
        if k == 0:
            return img
        return img.transpose([Image.ROTATE_90, Image.ROTATE_180, Image.ROTATE_270][k - 1])


def make_transform(stream: str, train: bool, image_size: int = IMG_SIZE) -> transforms.Compose:
    """
    مفيش ColorJitter ولا GaussianBlur: الاتنين بيمسحوا آثار التلاعب
    (الـ blur بالذات بيقتل الـ noise اللي الموديل المفروض يتعلم منه).
    """
    if stream not in STREAMS:
        raise ValueError(f"Unknown stream: {stream}")

    pre = [ELA()] if stream == "ela" else []
    aug = [transforms.RandomHorizontalFlip(0.5),
           transforms.RandomVerticalFlip(0.5),
           RandomRot90()] if train else []

    # srm: NEAREST عشان الـ bilinear بيعمل smoothing للـ noise
    interp = (transforms.InterpolationMode.NEAREST if stream == "srm"
              else transforms.InterpolationMode.BILINEAR)
    tail = [transforms.Resize((image_size, image_size), interpolation=interp),
            transforms.ToTensor()]
    if stream != "srm":                      # الـ srm بيتعامل مع [0,1] جوّه الموديل
        tail.append(transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD))
    return transforms.Compose(pre + aug + tail)


# ---------------- DATASETS ----------------
class StreamDataset(Dataset):
    """يقبل مسار أو ImageFolder جاهز."""
    def __init__(self, root_or_folder, tf):
        self.ds = (root_or_folder
                   if isinstance(root_or_folder, datasets.ImageFolder)
                   else datasets.ImageFolder(root_or_folder))
        self.tf      = tf
        self.classes = self.ds.classes
        self.samples = self.ds.samples
        self.targets = self.ds.targets

    def __len__(self): return len(self.ds)

    def __getitem__(self, idx):
        img, label = self.ds[idx]
        return self.tf(img), label


# ---------------- MODEL ----------------
class SRMConv(nn.Module):
    """3 فلاتر SRM ثابتة (مش بتتدرّب) + truncation، الدخل صورة في [0,1]."""
    def __init__(self):
        super().__init__()
        k1 = np.array([[0, 0, 0, 0, 0], [0, -1, 2, -1, 0], [0, 2, -4, 2, 0],
                       [0, -1, 2, -1, 0], [0, 0, 0, 0, 0]], np.float32) / 4.0
        k2 = np.array([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2],
                       [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], np.float32) / 12.0
        k3 = np.array([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 1, -2, 1, 0],
                       [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]], np.float32) / 2.0
        w = torch.from_numpy(np.stack([k1, k2, k3]))          # (3,5,5)
        w = w.unsqueeze(1).repeat(1, 3, 1, 1) / 3.0           # (3,3,5,5)
        self.register_buffer("weight", w)
        self.bn = nn.BatchNorm2d(3)

    def forward(self, x):
        x = F.conv2d(x * 255.0, self.weight, padding=2)
        x = torch.clamp(x, -3.0, 3.0) / 3.0
        return self.bn(x)


def _backbone(num_classes: int, arch: str) -> nn.Module:
    if arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        m.fc = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(m.fc.in_features, num_classes))
    elif arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(m.fc.in_features, num_classes))
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.classifier = nn.Sequential(nn.Dropout(DROPOUT),
                                     nn.Linear(m.classifier[1].in_features, num_classes))
    elif arch == "convnext_tiny":
        m = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
        m.classifier[2] = nn.Linear(m.classifier[2].in_features, num_classes)
    else:
        raise ValueError(f"Unknown arch: {arch}")
    return m


def build_model(num_classes: int, arch: str = ARCH, stream: str = "rgb") -> nn.Module:
    m = _backbone(num_classes, arch)
    if stream == "srm":
        m = nn.Sequential(SRMConv(), m)
    return m


def param_groups(model: nn.Module, lr: float, head_lr: float, wd: float):
    """الـ head الجديد بياخد LR أعلى من الـ backbone المتدرّب مسبقاً."""
    head, body = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (head if (".fc." in f".{name}" or ".classifier." in f".{name}") else body).append(p)
    return [{"params": body, "lr": lr, "weight_decay": wd},
            {"params": head, "lr": head_lr, "weight_decay": wd}]
