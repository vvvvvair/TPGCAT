import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.ops import box_convert, clip_boxes_to_image, nms
from tpgcat.checkpoint import load_weights, read_checkpoint
from tpgcat.data import image_tensor
from tpgcat.model import TPGCAT


def _axis_candidates(starts, ends, thresholds):
    coordinates = np.concatenate((starts, ends))
    order = np.argsort(coordinates, kind="stable")
    gaps = np.diff(coordinates[order])
    seen = set()
    candidates = []
    for threshold in sorted({float(value) for value in thresholds}):
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("Thresholds must be finite and nonnegative")
        indices = np.empty(len(coordinates), dtype=np.int64)
        indices[order] = np.concatenate(([0], np.cumsum(gaps > threshold)))
        start, end = (indices[: len(starts)], indices[len(starts) :] - 1)
        if np.any(end < start):
            continue
        signature = indices.tobytes()
        if signature not in seen:
            seen.add(signature)
            candidates.append((threshold, start, end))
    return candidates


def _grid_score(positions):
    sr, er, sc, ec = positions.T
    rows, columns = (int(er.max()) + 1, int(ec.max()) + 1)
    difference = np.zeros((rows + 1, columns + 1), dtype=np.int32)
    for r, c, value in ((sr, sc, 1), (er + 1, sc, -1), (sr, ec + 1, -1), (er + 1, ec + 1, 1)):
        np.add.at(difference, (r, c), value)
    coverage = difference.cumsum(0).cumsum(1)[:-1, :-1]
    occupancy_error = float(np.abs(coverage - 1).mean())
    imbalance = float(coverage.sum(1).std() / columns + coverage.sum(0).std() / rows)
    return (occupancy_error, imbalance)


def search_logical_positions(boxes, row_thresholds=range(21), column_thresholds=range(26)):
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError("Expected boxes with shape [N, 4] in XYXY format")
    if not torch.isfinite(boxes).all():
        raise ValueError("Boxes must be finite")
    if len(boxes) == 0:
        return {
            "positions": torch.empty((0, 4), dtype=torch.long, device=boxes.device),
            "row_threshold": None,
            "column_threshold": None,
            "score": (0.0, 0.0),
        }
    values = boxes.detach().to(device="cpu", dtype=torch.float64).numpy()
    if np.any(values[:, 2:] <= values[:, :2]):
        raise ValueError("Boxes must have positive width and height")
    rows = _axis_candidates(values[:, 1], values[:, 3], row_thresholds)
    columns = _axis_candidates(values[:, 0], values[:, 2], column_thresholds)
    if not rows or not columns:
        raise ValueError("No valid threshold partition; include a smaller threshold (e.g. 0)")
    best = None
    for row_threshold, sr, er in rows:
        for column_threshold, sc, ec in columns:
            positions = np.stack((sr, er, sc, ec), axis=1)
            score = _grid_score(positions)
            key = (*score, row_threshold, column_threshold)
            if best is None or key < best[0]:
                best = (key, positions)
    key, positions = best
    return {
        "positions": torch.as_tensor(positions.copy(), device=boxes.device),
        "row_threshold": key[2],
        "column_threshold": key[3],
        "score": key[:2],
    }


@torch.inference_mode()
def predict(model, image, path, args):
    output = model(image_tensor(image).unsqueeze(0).to(args.device))
    logits = output["pred_logits"][0]
    scores, indices = logits.sigmoid().flatten().topk(len(logits))
    valid = scores > args.confidence
    scores, indices = scores[valid], indices[valid]
    labels = indices % logits.shape[1]
    boxes = box_convert(output["pred_boxes"][0, indices // logits.shape[1]], "cxcywh", "xyxy")
    boxes *= boxes.new_tensor(image.size * 2)
    keep = nms(boxes, scores, 0.1)
    boxes = clip_boxes_to_image(boxes[keep], (image.height, image.width))
    valid = (boxes[:, 2:] > boxes[:, :2]).all(1)
    boxes, scores, labels = boxes[valid], scores[keep][valid], labels[keep][valid]
    result = search_logical_positions(
        boxes, range(args.row_max_threshold + 1), range(args.column_max_threshold + 1)
    )
    positions = result.pop("positions")
    if not (len(boxes) == len(scores) == len(labels) == len(positions)):
        raise ValueError("Detection and logical position counts differ")
    cells = [
        {"box": box, "score": score, "label": label, "logic_axis": axis}
        for box, score, label, axis in zip(
            boxes.tolist(), scores.tolist(), labels.tolist(), positions.tolist()
        )
    ]
    cells.sort(key=lambda cell: (cell["logic_axis"][0], cell["logic_axis"][2]))
    thresholds = (
        {"row": result["row_threshold"], "column": result["column_threshold"]} if cells else None
    )
    return {
        "filename": path.name,
        "width": image.width,
        "height": image.height,
        "thresholds": thresholds,
        "threshold_search": result,
        "cells": cells,
    }


def write_xml(result, path):
    root = ET.Element("annotation")
    ET.SubElement(root, "filename").text = result["filename"]
    size = ET.SubElement(root, "size")
    for key in ("width", "height"):
        ET.SubElement(size, key).text = str(result[key])
    search = ET.SubElement(root, "threshold_search")
    for key, value in result["threshold_search"].items():
        ET.SubElement(search, key).text = str(value)
    for cell in result["cells"]:
        obj = ET.SubElement(root, "object")
        ET.SubElement(obj, "name").text = "cell"
        ET.SubElement(obj, "score").text = str(cell["score"])
        bounds = ET.SubElement(obj, "bndbox")
        for key, value in zip(("xmin", "ymin", "xmax", "ymax"), cell["box"]):
            ET.SubElement(bounds, key).text = str(value)
        attributes = ET.SubElement(obj, "attributes")
        for key in ("logic_axis", "label"):
            attr = ET.SubElement(attributes, "attribute")
            ET.SubElement(attr, "name").text = key
            ET.SubElement(attr, "value").text = str(cell[key])
    if hasattr(ET, "indent"):
        ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def draw_cells(image, cells, path):
    painter = ImageDraw.Draw(image)
    line = max(1, round(min(image.size) / 700))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", max(13, min(28, round(image.width / 85))))
    except OSError:
        font = ImageFont.load_default()
    for cell in cells:
        x, y, right, bottom = cell["box"]
        right = min(image.width - 1, max(int(x), int(right)))
        bottom = min(image.height - 1, max(int(y), int(bottom)))
        painter.rectangle((int(x), int(y), right, bottom), outline="red", width=line)
        text = "[" + ",".join(map(str, cell["logic_axis"])) + "]"
        left, top, r, b = font.getbbox(text)
        tag = Image.new("RGB", (r - left + 4, b - top + 4), "white")
        ImageDraw.Draw(tag).text((2 - left, 2 - top), text, font=font, fill="#003bb5")
        tag.thumbnail(
            (max(1, right - int(x) - 2 * line), max(1, bottom - int(y) - 2 * line)),
            getattr(Image, "Resampling", Image).LANCZOS,
        )
        image.paste(tag, (int(x) + line, int(y) + line))
    image.save(path, quality=96, subsampling=0)


def infer(args):
    paths = [args.input]
    if args.input.is_dir():
        paths = sorted(
            p
            for p in args.input.iterdir()
            if p.is_file()
            and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
        )
    if not paths:
        raise ValueError(f"No images found in {args.input}")
    if len({p.stem.casefold() for p in paths}) != len(paths):
        raise ValueError("Duplicate image stems. Use separate output directories.")
    if args.visual and any(p.parent.resolve() == args.output.resolve() for p in paths):
        raise ValueError("Choose a separate output directory to protect source images.")
    args.output.mkdir(parents=True, exist_ok=True)
    model = TPGCAT()
    checkpoint = read_checkpoint(args.checkpoint)
    if args.weights == "ema" and checkpoint.get("ema") is None:
        raise ValueError("Checkpoint does not contain EMA weights")
    load_weights(model, checkpoint, prefer_ema=args.weights != "model")
    del checkpoint
    model.to(args.device).eval()
    for path in paths:
        with Image.open(path) as source:
            image = source.convert("RGB")
        result = predict(model, image, path, args)
        write_xml(result, args.output / (path.stem + ".xml"))
        if args.visual:
            draw_cells(image, result["cells"], args.output / (path.stem + ".jpg"))
        search = result["threshold_search"]
        print(
            f"{path.name}: {len(result['cells'])} cells, thresholds=({search['row_threshold']}, {search['column_threshold']}), score={search['score']}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", "-r", "--resume", required=True)
    parser.add_argument("--input", "-f", "--im-file", type=Path, required=True)
    parser.add_argument("--output", "-o", "--output-dir", type=Path, default=Path("predictions"))
    parser.add_argument("--confidence", "--score-threshold", type=float, default=0.5)
    parser.add_argument("-d", "--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--weights", choices=["auto", "model", "ema"], default="auto")
    parser.add_argument("--row-max-threshold", type=int, default=21)
    parser.add_argument("--column-max-threshold", type=int, default=21)
    parser.add_argument("-v", "--visual", action="store_true", default=True)
    parser.add_argument("--no-visual", dest="visual", action="store_false")
    args = parser.parse_args()
    if min(args.row_max_threshold, args.column_max_threshold) < 0:
        parser.error("Maximum thresholds must be nonnegative")
    if not 0 <= args.confidence <= 1:
        parser.error("Confidence must be between 0 and 1")
    infer(args)
