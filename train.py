import argparse
import logging
import math
import sys
from copy import deepcopy
from datetime import timedelta
from functools import partial
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    print("Starting TPGCAT: importing PyTorch and training modules...", flush=True)

import torch
from torch.utils.data import DataLoader
from tpgcat.checkpoint import load_weights, read_checkpoint
from tpgcat.data import TableDataset, collate_tables
from tpgcat.loss import table_losses
from tpgcat.model import TPGCAT


def build_optimizer(model):
    backbone, norms, rest = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("backbone."):
            backbone.append(param)
        elif "norm" in name or "bn" in name:
            norms.append(param)
        else:
            rest.append(param)
    groups = [
        {"params": backbone, "lr": 1e-5},
        {"params": norms, "weight_decay": 0.0},
        {"params": rest},
    ]
    return torch.optim.AdamW(groups, lr=1e-4, weight_decay=1e-4)


@torch.no_grad()
def update_ema(ema, model, step):
    decay = 0.9999 * (1 - math.exp(-step / 2000))
    current = model.state_dict()
    for key, value in ema.state_dict().items():
        if value.is_floating_point():
            value.mul_(decay).add_(current[key], alpha=1 - decay)
        else:
            value.copy_(current[key])


def build_amp(device):
    enabled = device.type == "cuda"
    if hasattr(getattr(torch, "amp", None), "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=enabled)
        autocast = partial(torch.amp.autocast, "cuda", enabled=enabled)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=enabled)
        autocast = partial(torch.cuda.amp.autocast, enabled=enabled)
    return scaler, autocast


def duration(seconds):
    return str(timedelta(seconds=int(seconds)))


def metrics(values):
    return "  ".join(f"{name}={value:.5f}" for name, value in values.items())


def train(args):
    started = perf_counter()
    args.output.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(args.output / "log.txt", encoding="utf-8"),
        ],
        force=True,
    )
    log = logging.info
    device = torch.device(args.device)
    log(
        "Start training | torch=%s device=%s epochs=%d batch_size=%d workers=%d print_freq=%d output=%s",
        torch.__version__,
        device,
        args.epochs,
        args.batch_size,
        args.workers,
        args.print_freq,
        args.output,
    )
    log("Loading annotations %s | images=%s", args.annotations, args.images)
    dataset = TableDataset(args.images, args.annotations)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_tables,
    )
    log(
        "Loaded %d images, %d batches per epoch in %.1fs. Building TPGCAT...",
        len(dataset),
        len(loader),
        perf_counter() - started,
    )
    model = TPGCAT()
    log("Initializing weights: %s", args.resume or args.weights or args.backbone or "random")
    state = {}
    if args.resume:
        state = read_checkpoint(args.resume)
        load_weights(model, state, prefer_ema=False)
    elif args.weights:
        load_weights(model, read_checkpoint(args.weights))
    elif args.backbone:
        load_weights(model.backbone, read_checkpoint(args.backbone))
    train_stem = state.get("train_stem", not (args.backbone or args.weights or args.resume))
    model.backbone.conv1.requires_grad_(train_stem)
    model.to(device)
    ema = deepcopy(model).eval().requires_grad_(False)
    optimizer = build_optimizer(model)
    scaler, autocast = build_amp(device)
    if args.resume:
        optimizer.load_state_dict(state["optimizer"])
        if state.get("ema"):
            load_weights(ema, state)
        if state.get("scaler") and scaler.is_enabled():
            scaler.load_state_dict(state["scaler"])
    start = state.get("last_epoch", -1) + 1
    step = state.get(
        "step",
        state.get("ema", {}).get(
            "updates", state.get("lr_warmup_scheduler", {}).get("last_step", start * len(loader))
        ),
    )
    focal_weight = (
        args.focal_weight if args.focal_weight is not None else state.get("focal_weight", 0.0)
    )
    del state
    log(
        "Trainable parameters=%d | AMP=%s | focal_weight=%g | step=%d",
        sum(p.numel() for p in model.parameters() if p.requires_grad),
        scaler.is_enabled(),
        focal_weight,
        step,
    )
    if start >= args.epochs:
        log("Already completed %d epochs. Increase --epochs to continue.", start)
        return
    for epoch in range(start, args.epochs):
        totals = {}
        log("Epoch [%d/%d] loading first batch...", epoch + 1, args.epochs)
        epoch_start = previous = perf_counter()
        for batch, (images, targets) in enumerate(loader, 1):
            data_time = perf_counter() - previous
            if batch == 1:
                log(
                    "First batch ready in %.2fs | images=%d targets=%d | running forward and backward...",
                    data_time,
                    len(images),
                    sum(len(t["labels"]) for t in targets),
                )
            if step < 2000:
                for group, rate in zip(optimizer.param_groups, (1e-5, 1e-4, 1e-4)):
                    group["lr"] = rate * (step + 1) / 2000
            targets = [{k: v.to(device) for k, v in target.items()} for target in targets]
            optimizer.zero_grad(set_to_none=True)
            with autocast():
                prediction = model(images.to(device), targets)
            losses = table_losses(prediction, targets, focal_weight)
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                bad = [k for k, v in losses.items() if not torch.isfinite(v)]
                raise FloatingPointError(
                    f"Non-finite loss at epoch {epoch + 1}, batch {batch}: {bad}"
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 0.1, error_if_nonfinite=not scaler.is_enabled()
            )
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:
                step += 1
                update_ema(ema, model, step)
            values = {"loss": loss.detach(), **{name: v.detach() for name, v in losses.items()}}
            for name, value in values.items():
                totals[name] = totals.get(name, 0.0) + value
            if batch == 1 or batch % args.print_freq == 0 or batch == len(loader):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                elapsed = perf_counter() - epoch_start
                memory = (
                    torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0
                )
                current = dict(zip(values, torch.stack(list(values.values())).cpu().tolist()))
                log(
                    "Epoch [%d/%d] [%d/%d] step=%d eta=%s lr=%.3e backbone_lr=%.3e time=%.3fs data=%.3fs max_mem=%.0fMB  %s",
                    epoch + 1,
                    args.epochs,
                    batch,
                    len(loader),
                    step,
                    duration(elapsed / batch * (len(loader) - batch)),
                    optimizer.param_groups[-1]["lr"],
                    optimizer.param_groups[0]["lr"],
                    perf_counter() - previous,
                    data_time,
                    memory,
                    metrics(current),
                )
            previous = perf_counter()
        averages = dict(
            zip(totals, (torch.stack(list(totals.values())) / len(loader)).cpu().tolist())
        )
        log(
            "Averaged stats | epoch=%d time=%s  %s",
            epoch + 1,
            duration(perf_counter() - epoch_start),
            metrics(averages),
        )
        path = args.output / "last.pth"
        temp = path.with_suffix(".tmp")
        log("Saving checkpoint %s", path)
        torch.save(
            {
                "model": model.state_dict(),
                "ema": {"module": ema.state_dict(), "updates": step},
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "last_epoch": epoch,
                "step": step,
                "train_stem": train_stem,
                "focal_weight": focal_weight,
            },
            temp,
        )
        temp.replace(path)
        log("Checkpoint saved | epoch=%d step=%d path=%s", epoch + 1, step, path)
    log("Training time %s", duration(perf_counter() - started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", required=True)
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    source = parser.add_mutually_exclusive_group()
    for name in ("weights", "resume", "backbone"):
        source.add_argument("--" + name)
    parser.add_argument("--print-freq", "--print_freq", type=int, default=2000)
    parser.add_argument("--focal-weight", type=float)
    args = parser.parse_args()
    if args.print_freq <= 0:
        parser.error("--print-freq must be positive")
    if args.focal_weight is not None and (
        not math.isfinite(args.focal_weight) or args.focal_weight < 0
    ):
        parser.error("--focal-weight must be finite and nonnegative")
    train(args)
