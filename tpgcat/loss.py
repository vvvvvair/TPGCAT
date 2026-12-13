import torch
from scipy.optimize import linear_sum_assignment
from torch.nn import functional as F
from torchvision.ops import (
    box_convert,
    box_iou,
    generalized_box_iou,
    sigmoid_focal_loss,
)


def corners(boxes):
    return box_convert(boxes, "cxcywh", "xyxy")


@torch.no_grad()
def hungarian_match(logits, boxes, labels, targets):
    probability = logits.sigmoid()[:, labels]
    positive = -0.25 * (1 - probability).square() * (probability + 1e-7).log()
    negative = -0.75 * probability.square() * (1 - probability + 1e-7).log()
    cost = 2 * (positive - negative) + 5 * torch.cdist(boxes, targets, p=1)
    cost -= 2 * generalized_box_iou(corners(boxes), corners(targets))
    return tuple(torch.as_tensor(i, device=boxes.device) for i in linear_sum_assignment(cost.cpu()))


def coordinate_gaps(boxes):
    return boxes.sort(dim=0).values.diff(dim=0)


def region_losses(output, targets, text=False, denoising=None, focal_weight=0.0):
    vfl = bbox = giou = focal = 0.0
    alignment = output["pred_boxes"].new_zeros((), dtype=torch.float32)
    count = 0
    for i, target in enumerate(targets):
        logits = output["pred_logits"][i].float()
        boxes = output["pred_boxes"][i].float()
        truth = target["text_boxes" if text else "boxes"]
        labels = target["labels"]
        if denoising is None:
            src, dst = hungarian_match(logits, boxes, labels, truth)
            count += len(labels)
        else:
            src = denoising["dn_positive_idx"][i]
            dst = torch.arange(len(labels), device=boxes.device).repeat(denoising["dn_num_group"])
            count += len(dst)
        predicted, expected = boxes[src], truth[dst]
        a, b = corners(predicted), corners(expected)
        quality = box_iou(a.detach(), b).diagonal()
        scores = torch.zeros_like(logits)
        weights = 0.75 * logits.detach().sigmoid().square()
        scores[src, labels[dst]] = quality
        weights[src, labels[dst]] = quality
        vfl += F.binary_cross_entropy_with_logits(logits, scores, weight=weights, reduction="sum")
        bbox += F.l1_loss(predicted, expected, reduction="sum")
        giou += (1 - generalized_box_iou(a, b).diagonal()).sum()
        if focal_weight:
            classes = torch.zeros_like(logits)
            classes[src, labels[dst]] = 1
            focal += sigmoid_focal_loss(logits, classes, alpha=0.75, gamma=2.0, reduction="sum")
        if not text and len(a) > 1:
            alignment = alignment + F.l1_loss(coordinate_gaps(a), coordinate_gaps(b))
    count = max(count, 1)
    losses = {"loss_vfl": vfl / count, "loss_bbox": 5 * bbox / count, "loss_giou": 2 * giou / count}
    if not text:
        losses["loss_cell_align"] = 5 * alignment / len(targets)
    if focal_weight:
        losses["loss_focal"] = focal_weight * focal / count
    return losses


def table_losses(output, targets, focal_weight=0.0):
    losses = region_losses(output, targets, focal_weight=focal_weight)

    def add(prediction, suffix, **kwargs):
        terms = region_losses(prediction, targets, focal_weight=focal_weight, **kwargs)
        losses.update({name + suffix: value for name, value in terms.items()})

    for i, prediction in enumerate(output.get("aux_outputs", ())):
        add(prediction, f"_aux_{i}", text=i == 0)
    for i, prediction in enumerate(output.get("dn_aux_outputs", ())[1:]):
        add(prediction, f"_dn_{i}", denoising=output["dn_meta"])
    for i, prediction in enumerate(output.get("enc_aux_outputs", ())):
        add(prediction, f"_enc_{i}", text=True)
    return losses


def table_loss(output, targets):
    return sum(table_losses(output, targets).values())
