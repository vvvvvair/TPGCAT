import json
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.ops import box_convert
from torchvision.transforms.functional import resize, to_tensor

from .model import IMAGE_SIZE


def image_tensor(image):
    return to_tensor(resize(image.convert("RGB"), [IMAGE_SIZE, IMAGE_SIZE]))


def normalized_boxes(records, key, size):
    boxes = torch.tensor([item[key] for item in records], dtype=torch.float32).reshape(-1, 4)
    corners = box_convert(boxes, "xywh", "xyxy") / torch.tensor(size * 2)
    return box_convert(corners.clamp(0, 1), "xyxy", "cxcywh")


class TableDataset(Dataset):
    def __init__(self, images, annotations):
        self.root = Path(images)
        with open(annotations, encoding="utf-8") as stream:
            data = json.load(stream)
        self.images = data["images"]
        self.cells = defaultdict(list)
        for cell in data["annotations"]:
            if not cell.get("iscrowd"):
                self.cells[cell["image_id"]].append(cell)

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        info = self.images[index]
        records = self.cells[info["id"]]
        with Image.open(self.root / info["file_name"]) as image:
            pixels = image_tensor(image)
            text = normalized_boxes(records, "bbox", image.size)
            cells = normalized_boxes(records, "cell_bbox", image.size)
        valid = (text[:, 2:] > 0).all(1) & (cells[:, 2:] > 0).all(1)
        axes = torch.tensor([r["logic_axis"] for r in records]).reshape(-1, 4)
        labels = (axes[:, 1] > axes[:, 0]).long() + 2 * (axes[:, 3] > axes[:, 2]).long()
        return pixels, {"text_boxes": text[valid], "boxes": cells[valid], "labels": labels[valid]}


def collate_tables(batch):
    images, targets = zip(*batch)
    return torch.stack(images), targets
