"""MRNet workbook and native-depth NPY volumes."""
import ast
from pathlib import Path, PureWindowsPath

import numpy as np
import torch
from torch.utils.data import Dataset
# Load Pillow's native extension before torchvision loads its own DLLs on Windows.
from PIL import Image as _pillow_image
from torchvision.transforms import InterpolationMode, RandomAffine, RandomHorizontalFlip

DEFAULT_DATA_ROOT = Path("D:/dataset/MRNet")
LABEL_NAMES = ("Abnormal", "ACL", "Meniscus")
LABEL_CODES = (1, 2, 3)
PLANES = ("ax", "sag", "cor")


def read_records(path, include_labels=True):
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = iter(book.active.values)
        headers = next(rows)
        records = []
        for values in rows:
            row = dict(zip(headers, values))
            if row["Patient ID"] is None:
                continue
            patient = str(row["Patient ID"]).strip().zfill(4)
            label = row.pop("Label", None)
            if include_labels:
                target = ast.literal_eval(str(label))
                if not isinstance(target, (list, tuple)) or len(target) != 3 or any(v not in (0, 1) for v in target):
                    raise ValueError(f"Invalid label for {patient}: {target}")
                row.update({"Label": label, "target": list(map(float, target))})
            division = str(row["Division"]).strip().lower()
            if division not in ("train", "test"):
                raise ValueError(f"Unknown division for {patient}: {division}")
            row.update({"Patient ID": patient, "Division": division})
            records.append(row)
        return records
    finally:
        book.close()


def split_records(records):
    train = [row for row in records if row["Division"] == "train"]
    val = [row for row in records if row["Division"] == "test"]
    if not train or not val:
        raise ValueError("Both training and validation splits must be nonempty")
    for split in (train, val):
        if len({row["Patient ID"] for row in split}) != len(split):
            raise ValueError("Duplicate patient within split")
    if {row["Patient ID"] for row in train} & {row["Patient ID"] for row in val}:
        raise ValueError("Patient IDs overlap between splits")
    return train, val


def otsu_foreground_mask(volume):
    mask = np.zeros(volume.shape, dtype=bool)
    for source, destination in zip(volume, mask):
        low, high = float(source.min()), float(source.max())
        if low == high:
            continue  # A constant slice has no separable foreground.
        counts, edges = np.histogram(source, bins=256, range=(low, high))
        weights = counts.cumsum()[:-1].astype(np.float64)
        total = counts.sum()
        moments = (counts * np.arange(256)).cumsum()
        valid = (weights > 0) & (weights < total)
        score = np.full(255, -np.inf)
        score[valid] = ((total * moments[:-1][valid] - weights[valid] * moments[-1]) ** 2
                        / (weights[valid] * (total - weights[valid])))
        destination[:] = source >= edges[score.argmax() + 1]
    return mask


def otsu_background(volume):
    """Keep the original intensities on the low-intensity side of per-slice Otsu."""
    background = volume.copy()
    background[otsu_foreground_mask(volume)] = 0
    return background


class MRNetDataset(Dataset):
    def __init__(self, records, root, size=256, augment=False, degrees=10, translate=0.05,
                 include_background=False, foreground_only=False):
        self.records = records
        self.size = size
        self.paths = []
        self.affine = RandomAffine(degrees, translate=(translate, translate),
                                   interpolation=InterpolationMode.BILINEAR)
        self.flip = RandomHorizontalFlip()
        self.augment = augment
        self.include_background = include_background
        self.foreground_only = foreground_only
        for row in records:
            paths = []
            for plane in PLANES:
                value = str(row[f"{plane}_DICOM_Directory"])
                windows_path = PureWindowsPath(value)
                path = Path(value)
                if not (path.is_absolute() or windows_path.is_absolute()):
                    path = Path(root).joinpath(*windows_path.parts)
                if not path.is_file():
                    raise FileNotFoundError(f'{row["Patient ID"]}/{plane}: {path}')
                paths.append(path)
            self.paths.append(paths)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        views, backgrounds = [], []
        for path in self.paths[index]:
            volume = np.load(path, allow_pickle=False).astype(np.float32)
            if volume.ndim != 3 or not volume.size or not np.isfinite(volume).all():
                raise ValueError(f"Invalid NPY volume: {path}")
            depth = len(volume)
            if self.include_background:
                volume = np.concatenate((volume, otsu_background(volume)))
            elif self.foreground_only:
                volume *= otsu_foreground_mask(volume)
            x = torch.from_numpy(volume).div_(255)
            if x.shape[-2:] != (self.size, self.size):
                x = torch.nn.functional.interpolate(
                    x[:, None], (self.size, self.size), mode="bilinear", align_corners=False
                )[:, 0]
            if self.augment:
                # Treat slices as channels so one transform is applied to the entire view.
                x = self.flip(self.affine(x))
            rgb = x[:, None].expand(-1, 3, -1, -1)
            views.append(rgb[:depth])
            if self.include_background:
                backgrounds.append(rgb[depth:])
        row = self.records[index]
        exam = views, torch.tensor(row.get("target", []), dtype=torch.float32), row["Patient ID"]
        return (*exam, backgrounds) if self.include_background else exam

